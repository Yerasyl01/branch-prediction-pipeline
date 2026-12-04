"""
Notebook setup helper - run this first in any notebook.
This ensures proper imports and project configuration.
"""

import sys
from pathlib import Path

def setup_notebook():
    """Setup notebook environment with proper paths and imports."""
    # Add project root and src to path
    project_root = Path().resolve().parent
    src_path = project_root / 'src'
    
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv(project_root / '.env')
    
    # Common imports
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pymongo import MongoClient
    import json
    
    # Plot settings
    plt.style.use('seaborn-v0_8')
    sns.set_palette('husl')
    pd.set_option('display.max_columns', 100)
    pd.set_option('display.max_colwidth', 100)
    
    # Return commonly used objects
    return {
        'pd': pd,
        'np': np,
        'plt': plt,
        'sns': sns,
        'MongoClient': MongoClient,
        'json': json,
        'project_root': project_root,
    }

# Auto-run setup when imported
_ = setup_notebook()