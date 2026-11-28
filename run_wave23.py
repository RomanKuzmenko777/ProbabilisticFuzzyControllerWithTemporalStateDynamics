"""Run the original Wave 23 evaluation separately from the article experiment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == '__main__':
    from src.experiments import r29f_fast_search
    sys.argv = [sys.argv[0], '--wave23']
    r29f_fast_search.main()
