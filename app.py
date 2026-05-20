"""
Root entry point. Run: python app.py
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from coalforecast.ui.app import app

if __name__ == "__main__":
    app.run(debug=False, port=8050)
