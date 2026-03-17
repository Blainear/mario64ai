"""Add SIGSEGV handler to pc_main.c for crash diagnostics."""
import os

path = os.path.expanduser("~/sm64/src/pc/pc_main.c")
with open(path, "r") as f:
    code = f.read()

if "signal_handler" not in code:
    handler = '''
#include <signal.h>
#include <unistd.h>
#include <execinfo.h>

static void signal_handler(int sig) {
    void *array[20];
    int size = backtrace(array, 20);
    fprintf(stderr, "\\n=== CRASH: signal %d ===\\n", sig);
    backtrace_symbols_fd(array, size, 2);
    fprintf(stderr, "=== END CRASH ===\\n");
    _Exit(1);
}

'''
    code = code.replace('#include <stdlib.h>', '#include <stdlib.h>' + handler, 1)

    code = code.replace(
        'inited = 1;\n    while (1)',
        'signal(SIGSEGV, signal_handler);\n    signal(SIGABRT, signal_handler);\n    inited = 1;\n    while (1)'
    )

with open(path, "w") as f:
    f.write(code)
print("Crash handler patched")
