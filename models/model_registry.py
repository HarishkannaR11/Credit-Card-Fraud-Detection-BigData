"""
Model Registry Service for Fraud Detection System
Handles model versioning, storage, and hot-reloading
"""

import os
import json
import shutil
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
import joblib
import pickle
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from prometheus_client import Counter, Histogram, Gauge, generate_latest
import threading
import time
import hashlib

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelRegistry:
    def __init__(self, 
                 registry_path: str = "./models",
                 metadata_file: str = "registry.json"):
        
        self.registry_path = Path(registry_path)
        self.metadata_file = self.registry_path / metadata_file
        
        # Create registry directory
        self.registry_path.mkdir(exist_ok=True)
        
        # Initialize metadata
        self.metadata = self._load_metadata()
        
        # Prometheus metrics
        self.model_versions = Gauge('model_registry_versions_total', 'Total model versions')
        self.model_downloads = Counter('model_registry_downloads_total', 
                                     'Total model downloads', ['model_name', 'version'])
        self.model_uploads = Counter('model_registry_uploads_total', 
                                   'Total model uploads', ['model_name'])
        
        logger.info(f"Model Registry initialized at {self.registry_path}")
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load model metadata from file"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"models": {}, "latest_versions": {}}
    
    def _save_metadata(self):
        """Save model metadata to file"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def _calculate_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of model file"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def register_model(self, 
                      model_name: str,
                      model_file: str,
                      version: str = None,
                      description: str = "",
                      metrics: Dict[str, float] = None,
                      metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Register a new model version"""
        
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        # Auto-generate version if not provided
        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create model directory
        model_dir = self.registry_path / model_name
        model_dir.mkdir(exist_ok=True)
        
        # Version directory
        version_dir = model_dir / version
        version_dir.mkdir(exist_ok=True)
        
        # Copy model file
        model_file_path = version_dir / "model.pkl"
        shutil.copy2(model_file, model_file_path)
        
        # Calculate hash
        file_hash = self._calculate_hash(model_file_path)
        
        # Create model metadata
        model_info = {
            "name": model_name,
            "version": version,
            "created_at": datetime.now().isoformat(),
            "description": description,
            "file_path": str(model_file_path),
            "file_size": os.path.getsize(model_file_path),
            "file_hash": file_hash,
            "metrics": metrics or {},
            "metadata": metadata or {},
            "status": "active"
        }
        
        # Update registry metadata
        if model_name not in self.metadata["models"]:
            self.metadata["models"][model_name] = {}
        
        self.metadata["models"][model_name][version] = model_info
        self.metadata["latest_versions"][model_name] = version
        
        # Save metadata
        self._save_metadata()
        
        # Update metrics
        self.model_uploads.labels(model_name=model_name).inc()
        self.model_versions.set(len(self.metadata["models"].get(model_name, {})))
        
        logger.info(f"Registered model {model_name}:{version}")
        return model_info
    
    def get_model_info(self, model_name: str, version: str = None) -> Optional[Dict[str, Any]]:
        """Get model information"""
        if model_name not in self.metadata["models"]:
            return None
        
        if version is None:
            version = self.metadata["latest_versions"].get(model_name)
        
        if version is None or version not in self.metadata["models"][model_name]:
            return None
        
        return self.metadata["models"][model_name][version]
    
    def list_models(self) -> Dict[str, List[str]]:
        """List all models and their versions"""
        result = {}
        for model_name, versions in self.metadata["models"].items():
            result[model_name] = list(versions.keys())
        return result
    
    def get_model_path(self, model_name: str, version: str = None) -> Optional[str]:
        """Get path to model file"""
        model_info = self.get_model_info(model_name, version)
        if model_info:
            self.model_downloads.labels(model_name=model_name, version=version).inc()
            return model_info["file_path"]
        return None
    
    def delete_model_version(self, model_name: str, version: str) -> bool:
        """Delete a specific model version"""
        model_info = self.get_model_info(model_name, version)
        if not model_info:
            return False
        
        # Delete files
        version_dir = Path(model_info["file_path"]).parent
        if version_dir.exists():
            shutil.rmtree(version_dir)
        
        # Update metadata
        del self.metadata["models"][model_name][version]
        
        # Update latest version if necessary
        if self.metadata["latest_versions"].get(model_name) == version:
            remaining_versions = list(self.metadata["models"][model_name].keys())
            if remaining_versions:
                # Set latest to most recent
                latest_version = max(remaining_versions, 
                                   key=lambda v: self.metadata["models"][model_name][v]["created_at"])
                self.metadata["latest_versions"][model_name] = latest_version
            else:
                del self.metadata["latest_versions"][model_name]
        
        self._save_metadata()
        logger.info(f"Deleted model {model_name}:{version}")
        return True
    
    def promote_model(self, model_name: str, version: str) -> bool:
        """Promote a model version to latest"""
        if self.get_model_info(model_name, version):
            self.metadata["latest_versions"][model_name] = version
            self._save_metadata()
            
            # Create symlink for latest
            self._create_latest_symlink(model_name, version)
            logger.info(f"Promoted model {model_name}:{version} to latest")
            return True
        return False
    
    def _create_latest_symlink(self, model_name: str, version: str):
        """Create symlink to latest model version"""
        model_dir = self.registry_path / model_name
        latest_link = model_dir / "latest"
        version_dir = model_dir / version
        
        # Remove existing symlink
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        
        # Create new symlink
        try:
            latest_link.symlink_to(version_dir)
        except OSError:
            # Fallback: copy file instead of symlink (Windows compatibility)
            latest_model = latest_link / "model.pkl"
            latest_link.mkdir(exist_ok=True)
            shutil.copy2(version_dir / "model.pkl", latest_model)

# Flask API for Model Registry
app = Flask(__name__)
registry = ModelRegistry()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_count': len(registry.metadata['models']),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/models', methods=['GET'])
def list_models():
    """List all models"""
    return jsonify(registry.list_models())

@app.route('/models/<model_name>', methods=['GET'])
def get_model_versions(model_name: str):
    """Get all versions of a model"""
    models = registry.metadata['models'].get(model_name, {})
    return jsonify(list(models.keys()))

@app.route('/models/<model_name>/<version>', methods=['GET'])
def get_model_info(model_name: str, version: str):
    """Get model information"""
    model_info = registry.get_model_info(model_name, version)
    if model_info:
        return jsonify(model_info)
    return jsonify({'error': 'Model not found'}), 404

@app.route('/models/<model_name>/<version>/download', methods=['GET'])
def download_model(model_name: str, version: str):
    """Download model file"""
    model_path = registry.get_model_path(model_name, version)
    if model_path and os.path.exists(model_path):
        return send_file(model_path, as_attachment=True)
    return jsonify({'error': 'Model not found'}), 404

@app.route('/models/<model_name>/latest', methods=['GET'])
def get_latest_model(model_name: str):
    """Get latest model version info"""
    latest_version = registry.metadata['latest_versions'].get(model_name)
    if latest_version:
        return get_model_info(model_name, latest_version)
    return jsonify({'error': 'Model not found'}), 404

@app.route('/models/<model_name>/latest/download', methods=['GET'])
def download_latest_model(model_name: str):
    """Download latest model version"""
    latest_version = registry.metadata['latest_versions'].get(model_name)
    if latest_version:
        return download_model(model_name, latest_version)
    return jsonify({'error': 'Model not found'}), 404

@app.route('/models/<model_name>', methods=['POST'])
def upload_model(model_name: str):
    """Upload new model version"""
    try:
        if 'model_file' not in request.files:
            return jsonify({'error': 'No model file provided'}), 400
        
        file = request.files['model_file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded file temporarily
        temp_path = f"/tmp/{file.filename}"
        file.save(temp_path)
        
        # Get metadata from request
        version = request.form.get('version')
        description = request.form.get('description', '')
        metrics_str = request.form.get('metrics', '{}')
        metadata_str = request.form.get('metadata', '{}')
        
        try:
            metrics = json.loads(metrics_str)
            metadata = json.loads(metadata_str)
        except json.JSONDecodeError:
            metrics, metadata = {}, {}
        
        # Register model
        model_info = registry.register_model(
            model_name=model_name,
            model_file=temp_path,
            version=version,
            description=description,
            metrics=metrics,
            metadata=metadata
        )
        
        # Clean up temp file
        os.remove(temp_path)
        
        return jsonify(model_info), 201
        
    except Exception as e:
        logger.error(f"Error uploading model: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/models/<model_name>/<version>/promote', methods=['POST'])
def promote_model(model_name: str, version: str):
    """Promote model version to latest"""
    if registry.promote_model(model_name, version):
        return jsonify({'message': f'Model {model_name}:{version} promoted to latest'})
    return jsonify({'error': 'Model not found'}), 404

@app.route('/models/<model_name>/<version>', methods=['DELETE'])
def delete_model_version(model_name: str, version: str):
    """Delete model version"""
    if registry.delete_model_version(model_name, version):
        return jsonify({'message': f'Model {model_name}:{version} deleted'})
    return jsonify({'error': 'Model not found'}), 404

@app.route('/metrics', methods=['GET'])
def prometheus_metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': 'text/plain; charset=utf-8'}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8092, debug=False)