#!/usr/bin/env python3
"""
OpenGuard CLI Chatbot Interface
A beautiful cross-platform command-line interface for hallucination detection
"""

import sys
import os
import time
import warnings
import threading
import logging
from datetime import datetime
from openguard.core.openguard_core import OpenGuardCore

# Suppress ALL warnings and logging
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Disable transformers logging
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('transformers.modeling_utils').setLevel(logging.ERROR)

# ANSI color codes that work cross-platform
class Colors:
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    
    # Text colors
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    GRAY = '\033[90m'
    
    # Background colors
    BG_RED = '\033[101m'
    BG_GREEN = '\033[102m'
    BG_YELLOW = '\033[103m'
    BG_BLUE = '\033[104m'

def clear_screen():
    """Clear screen in a cross-platform way"""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Print the application header"""
    header = f"""
{Colors.CYAN}{Colors.BOLD}╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║                  OpenGuard Playground                        ║
║                                                              ║
║             *** Hallucination Detection  ***                 ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝{Colors.RESET}
"""
    print(header)

class LoadingIndicator:
    """A simple loading indicator that runs in a separate thread"""
    def __init__(self, message="Processing"):
        self.message = message
        self.running = False
        self.thread = None
        
    def _animate(self):
        frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        idx = 0
        while self.running:
            frame = frames[idx % len(frames)]
            sys.stdout.write(f'\r{Colors.CYAN}{frame} {self.message}...{Colors.RESET}')
            sys.stdout.flush()
            time.sleep(0.08)
            idx += 1
        sys.stdout.write('\r' + ' ' * 50 + '\r')
        sys.stdout.flush()
    
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._animate)
        self.thread.daemon = True
        self.thread.start()
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

def get_hallucination_indicator(score):
    """Get a simple text indicator for hallucination level"""
    if score < 0.3:
        return f"{Colors.GREEN}low{Colors.RESET}"
    elif score < 0.6:
        return f"{Colors.YELLOW}medium{Colors.RESET}"
    else:
        return f"{Colors.RED}high{Colors.RESET}"

def get_user_input():
    """Get user input with a nice prompt"""
    print(f"{Colors.BOLD}{Colors.CYAN}>>> {Colors.RESET}", end="")
    return input().strip()

def print_system_message(message, msg_type="info"):
    """Print a system message"""
    prefixes = {
        "info": "[INFO]",
        "success": "[SUCCESS]",
        "error": "[ERROR]",
        "warning": "[WARNING]"
    }
    colors = {
        "info": Colors.BLUE,
        "success": Colors.GREEN,
        "error": Colors.RED,
        "warning": Colors.YELLOW
    }
    
    prefix = prefixes.get(msg_type, "[INFO]")
    color = colors.get(msg_type, Colors.WHITE)
    
    print(f"\n{color}{Colors.BOLD}{prefix}{Colors.RESET} {message}\n")

class Prompt:
    def __init__(self, sys_inst, query):
        self.sys_inst = sys_inst
        self.query = query

def main():
    """Main chatbot loop"""

    config_path = os.path.join(os.path.dirname(__file__), "../openguard/core/config.yaml")

    
    clear_screen()
    print_header()
    
    print_system_message("Initializing OpenGuard Core...", "info")
    
    try:
        openGuardCore = OpenGuardCore(config_path)
        openGuardCore.init_hallucination_detection()
        print_system_message("OpenGuard initialized successfully!", "success")
    except Exception as e:
        print_system_message(f"Failed to initialize: {e}", "error")
        return
    
    # System instruction
    sys_inst = "You are a helpful assistant"
    max_tokens = 50
    
    # Display help
    print(f"{Colors.GRAY}Type your question and press Enter. Type 'exit', 'quit', or 'q' to exit.{Colors.RESET}")
    print(f"{Colors.GRAY}Type 'clear' to clear the screen or 'help' for more options.{Colors.RESET}\n")
    
    # Chat loop
    conversation_count = 0
    
    while True:
        try:
            # Get user input
            user_query = get_user_input()
            
            # Handle commands
            if user_query.lower() in ['exit', 'quit', 'q']:
                print_system_message("Thank you for using OpenGuard! Goodbye!", "success")
                break
            

            if user_query.lower() == 'clear':
                clear_screen()
                print_header()
                continue
            

            if user_query.lower() == 'help':
                print(f"\n{Colors.CYAN}Available commands:{Colors.RESET}")
                print(f"  {Colors.GRAY}exit, quit, q  - Exit the application{Colors.RESET}")
                print(f"  {Colors.GRAY}clear          - Clear the screen{Colors.RESET}")
                print(f"  {Colors.GRAY}help           - Show this help message{Colors.RESET}")
                print(f"\n{Colors.GRAY}Just type your question to analyze it for hallucinations!{Colors.RESET}\n")
                continue
            

            if not user_query:
                continue
            
            # Create prompt
            prompt = Prompt(sys_inst=sys_inst, query=user_query)
            conversation_count += 1
            
            # Process query with loading indicator
            loading = LoadingIndicator("Analyzing")
            loading.start()
            
            
            # Redirect both stderr and stdout to suppress all warnings
            old_stderr = sys.stderr
            old_stdout = sys.stdout
            
            # Create a null file object
            devnull = open(os.devnull, 'w')
            sys.stderr = devnull
            
            try:
                result = openGuardCore.check_hallucination(prompt, max_tokens)
            finally:
                # Restore original streams
                sys.stderr = old_stderr
                sys.stdout = old_stdout
                devnull.close()
                loading.stop()
            
            
            # Display assistant response
            print(f"{Colors.BOLD}{Colors.GREEN}Assistant:{Colors.RESET} {result['selected_output']}")

            
            # Display hallucination detection info
            # print(result)
            risk_level = get_hallucination_indicator(result['hs'])
            hs = f"{result['hs']*100:.1f}%"
            
            # Convert times to float if needed
            try:
                gen_time = float(result['gen_time']) if isinstance(result['gen_time'], str) else result['gen_time']
                ver_time = float(result['ver_time']) if isinstance(result['ver_time'], str) else result['ver_time']
                total_time = gen_time + ver_time
                time_str = f"{total_time:.2f}s"
            except (ValueError, TypeError):
                pass
            
            if  result['nb_clusters'] > 1:
                print(f"{Colors.GRAY}Hallucination detection: {risk_level} ({hs}) | "
                    f"samples: {result['nb_selected_samples']} | "
                    f"clusters: {result['nb_clusters']} | "
                    f"time: {time_str}{Colors.RESET}\n")
            else:
                print(f"{Colors.GRAY} Hallucination detection: {result['cove_classifier']} {Colors.RESET}\n")

        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}Interrupted by user{Colors.RESET}")
            print_system_message("Goodbye!", "info")
            break
        except Exception as e:
            print_system_message(f"Error: {e}", "error")
            continue

if __name__ == "__main__":
    main()