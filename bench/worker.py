"""Choose one memory tier when a model loads, then become that worker."""

import os
from pathlib import Path
import sys


def command(args, roomy):
    """The shared command is followed by two mutually exclusive argument lists."""
    lean = args.index("--lean")
    split = args.index("--roomy", lean + 1)
    return args[:lean] + (args[split + 1:] if roomy else args[lean + 1:split])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure

    # Only a supervised launch can opt in to a larger worker.
    measure.SENSOR_LIBRARY = os.environ.pop("LOCAL_AI_SENSOR", None)
    lean = os.environ.pop("LOCAL_AI_LEAN", "0") == "1"
    roomy = False
    if measure.SENSOR_LIBRARY and not lean:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        roomy = measure.has_room(measure._sample(None), ram)
    argv = command(sys.argv[1:], roomy)
    print("Local AI worker:", "roomy" if roomy else "lean", flush=True)
    os.execv(argv[0], argv)
