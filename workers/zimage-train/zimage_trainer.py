"""Z-Image child entry point; shared safe hooks and supervisor protocol."""
import os
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / 'moss-train'))
from supervisor import OFFLINE_ENV

# Set even for direct child invocation, before importing any Toolkit/torch code.
os.environ.update(OFFLINE_ENV)
from trainer import child_main
from zimage_model import setup_model
from zimage_sampling import ZImageToolkitPreview


if __name__ == '__main__':
    raise SystemExit(child_main(Path(sys.argv[1]), Path(sys.argv[2]), model_setup=setup_model,
                               process_type='lab_zimage', preview_type=ZImageToolkitPreview))
