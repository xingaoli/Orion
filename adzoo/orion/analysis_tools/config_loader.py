"""
Configuration loader for analysis tools.
Loads environment variables from .env file.
"""
import os
from pathlib import Path
from typing import Optional


def get_analysis_tools_dir() -> Path:
    """Get the analysis tools directory."""
    # Current file is at: adzoo/orion/analysis_tools/config_loader.py
    return Path(__file__).parent


def get_project_root() -> Path:
    """Get the project root directory (Orion/)."""
    # Current file is at: adzoo/orion/analysis_tools/config_loader.py
    # Project root is 4 levels up
    return Path(__file__).parent.parent.parent.parent


def load_env_config(env_file: Optional[str] = None) -> dict:
    """
    Load configuration from environment variables.

    Args:
        env_file: Optional path to .env file. If None, looks for .env in analysis_tools directory.

    Returns:
        Dictionary with configuration values
    """
    if env_file is None:
        env_file = get_analysis_tools_dir() / '.env'

    # Load from .env file if it exists
    if isinstance(env_file, Path) and env_file.exists():
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())

    project_root = get_project_root()

    config = {
        # B2D Data Paths
        'B2D_DATA_ROOT': os.getenv('B2D_DATA_ROOT',
                                    str(project_root / 'data' / 'bench2drive_mini' / 'bench2drive')),
        'B2D_MAP_ROOT': os.getenv('B2D_MAP_ROOT',
                                   str(project_root / 'data' / 'bench2drive_mini' / 'bench2drive' / 'maps')),
        'B2D_INFO_ROOT': os.getenv('B2D_INFO_ROOT',
                                    str(project_root / 'data' / 'bench2drive_mini' / 'infos')),

        # B2D Image Paths
        'B2D_IMG_PATH_MINI': os.getenv('B2D_IMG_PATH_MINI',
                                        str(project_root / 'data' / 'bench2drive_mini' / 'bench2drive')),
        'B2D_IMG_PATH_FULL': os.getenv('B2D_IMG_PATH_FULL',
                                        str(project_root / 'data' / 'bench2drive_full' / 'bench2drive')),

        # Output Paths
        'OUT_DIR': os.getenv('OUT_DIR', str(project_root / 'output' / 'format_data')),
    }

    return config


def get_config() -> dict:
    """
    Get configuration singleton.
    Loads environment variables once and caches the result.

    Returns:
        Dictionary with configuration values
    """
    if not hasattr(get_config, '_cache'):
        get_config._cache = load_env_config()
    return get_config._cache
