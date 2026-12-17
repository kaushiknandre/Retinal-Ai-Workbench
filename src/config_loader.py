"""
# Configuration Loader
This module provides a utility for loading and merging configuration files.
It is designed to handle different execution environments (e.g., 'local' vs. 'cloud')
by merging a base configuration with an environment-specific one.

## Design
- `load_config(env_config_path)`: The main function.
- It automatically finds `base_config.yaml` in the same directory as the
  provided `env_config_path`.
- It loads the base config.
- It loads the environment-specific config.
- It performs a recursive merge, allowing environment settings to
  override base settings, even for nested dictionaries.

## Usage
```python
from config_loader import load_config
# This will also load 'configs/base_config.yaml' and merge it
config = load_config('configs/local_config.yaml')
print(config['data_root'])
```
"""

import yaml
import os
from typing import Dict, Any

def _recursive_merge(base_dict: Dict, override_dict: Dict) -> Dict:
    """
    Recursively merges two dictionaries. Values from override_dict take precedence.
    """
    merged = base_dict.copy()
    for key, value in override_dict.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # If both are dicts, recurse
            merged[key] = _recursive_merge(merged[key], value)
        else:
            # Otherwise, just override
            merged[key] = value
    return merged

def load_config(env_config_path: str) -> Dict[str, Any]:
    """
    Loads and merges a base configuration with an environment-specific config.

    The base configuration file is assumed to be named 'base_config.yaml'
    and located in the same directory as the environment-specific config file.

    Args:
        env_config_path (str): The file path to the environment-specific
                               configuration (e.g., 'configs/local_config.yaml').

    Returns:
        Dict[str, Any]: A dictionary containing the merged configuration.

    Raises:
        FileNotFoundError: If either the base or environment config file
                           cannot be found.
    """
    # Find the base config path relative to the env config path
    config_dir = os.path.dirname(env_config_path)
    base_config_path = os.path.join(config_dir, 'base_config.yaml')

    if not os.path.exists(base_config_path):
        raise FileNotFoundError(f"Base config not found at: {base_config_path}")

    if not os.path.exists(env_config_path):
        raise FileNotFoundError(f"Env config not found at: {env_config_path}")

    # Load base config
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
        if base_config is None:
            base_config = {}

    # Load environment-specific config
    with open(env_config_path, 'r') as f:
        env_config = yaml.safe_load(f)
        if env_config is None:
            env_config = {}

    # Perform the recursive merge
    merged_config = _recursive_merge(base_config, env_config)

    return merged_config

if __name__ == '__main__':
    # Example usage:
    # Create dummy config files to test
    os.makedirs('configs_demo', exist_ok=True)
    with open('configs_demo/base_config.yaml', 'w') as f:
        yaml.dump({
            'model': 'PDA-UNET',
            'learning_rate': 0.001,
            'data_root': '/data',
            'image_size': [512, 512]
        }, f)
    
    with open('configs_demo/local_config.yaml', 'w') as f:
        yaml.dump({
            'data_root': 'C:/my_project/data',
            'learning_rate': 0.005 # Override
        }, f)

    print("--- Testing Config Loader ---")
    try:
        config = load_config('configs_demo/local_config.yaml')
        print("Merged Config:")
        print(yaml.dump(config, indent=2))
        
        # Test override
        assert config['data_root'] == 'C:/my_project/data'
        assert config['learning_rate'] == 0.005
        assert config['model'] == 'PDA-UNET'
        print("\nTest PASSED: Configs merged and overridden correctly.")

    except FileNotFoundError as e:
        print(f"Test FAILED: {e}")