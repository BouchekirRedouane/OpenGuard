import sys
import time
import threading
from functools import wraps
import logging
#import demjson3
from json_repair import repair_json
import json
from ...utils.logging import OpenGuardLogger


def json_parser(input_str: str):
    logger = OpenGuardLogger.get_logger()
    

    try:
        return json.loads(input_str)
    except Exception as e:
        logger.warning(f": {e}")
        pass


    try:
        # Try repairing the malformed JSON
        logger.info(f"Failed to parse JSON, try repairing the malformed JSON.")
        repaired = repair_json(input_str)
        return json.loads(repaired)
    except Exception as e:
        logger.error(f"Failed to parse JSON robustly: {e}")
        raise RuntimeError(f"Failed to parse JSON robustly: {e}")


def show_spinner(message: str = "Processing..."):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            stop_spinner = False
            success = False

            spinner_lock = threading.Lock()  # ensure prints don't conflict with spinner

            def spinner():
                symbols = ["|", "/", "-", "\\"]
                idx = 0
                while not stop_spinner:
                    with spinner_lock:
                        sys.stdout.write(f"\r    -> {message} {symbols[idx % len(symbols)]}")
                        sys.stdout.flush()
                    idx += 1
                    time.sleep(0.3)
                # Clear spinner line
                with spinner_lock:
                    sys.stdout.write("\r" + " " * (len(message) + 4) + "\r")
                    sys.stdout.flush()

            t = threading.Thread(target=spinner)
            t.daemon = True
            t.start()

            try:
                result = func(*args, **kwargs)
                success = True
            except Exception as e:
                success = False
                raise
            finally:
                stop_spinner = True
                t.join()

                with spinner_lock:
                    #sys.stdout.write("\n")
                    sys.stdout.write(f"\r    -> {message} ✓\n")
                    sys.stdout.flush()

            return result
        return wrapper
    return decorator



