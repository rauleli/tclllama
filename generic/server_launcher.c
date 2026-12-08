/**
 * ========================================================================
 * @file server_launcher.c
 * @brief Supervise one Linux foreground Tcl-Llama service host.
 * Project: Tcl-Llama
 * Module: Server process supervision
 * License: See LICENSE.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     tclllama-server ?--config path? ?--set key value ...?
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Linux procfs and libc, and Tcl 8.6 on PATH.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Resolves server_cli.tcl beside the real executable using /proc/self/exe.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     TCLLLAMA_SERVER_TCLSH selects the interpreter, default tclsh.
 *     SERVER.md describes service settings and watchdog deadlines.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run in the foreground. Send SIGINT or SIGTERM to the launcher.
 *     Returns 0 after confirmed stop, 2 for startup errors, 3 after escalation.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Fork and exec a fresh interpreter, monitor its private pulse pipe,
 *     request stop by EOF, and collect that generation before returning.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     A launch creates one generation and never replays work.
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     SERVER.md and EXECUTION.md.
 *
 * ========================================================================
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ========================================================================
 * Module: Server process supervision
 * Description: Own stop control, watchdog timing and host collection.
 * Public API: Foreground launcher command.
 * Internal groups: Startup and supervision.
 * State: One signal latch; process bookkeeping stays local to supervision.
 * Dependencies: POSIX process APIs and Linux parent death notification.
 * Lifecycle: The parent waits for the only child on every post-fork path.
 * Restrictions: The signal handler only records a stop request.
 * ========================================================================
 */

enum {
    START_MS = 15000,
    QUIET_MS = 5000,
    STOP_MS = 12000,
    POLL_MS = 100
};

static volatile sig_atomic_t stop_requested;


/* ---------- Startup ---------- */

/**
 * @brief Latch an operator stop request.
 * @param[in] signo Delivered signal number.
 * @par Execution cycle
 * Runs asynchronously on SIGINT or SIGTERM. The monitor consumes the latch.
 */
static void request_stop(int signo) {
    (void)signo;
    stop_requested = 1;
}

/**
 * @brief Read the monotonic wall-time counter in milliseconds.
 * @return Current stamp, or -1 on clock failure.
 */
static int64_t monotonic_ms(void) {
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) == -1) {
        return -1;
    }
    return (int64_t)stamp.tv_sec * 1000 + stamp.tv_nsec / 1000000;
}

/**
 * @brief Replace the freshly forked child with the Tcl host.
 * @param[in] parent Expected live launcher PID.
 * @param[in] control Pipe whose read end is inherited by Tcl.
 * @param[in] pulse Pipe whose write end is inherited by Tcl.
 * @param[in] command Null-terminated interpreter argument vector.
 * @par Errors
 * Prints a bounded diagnostic and exits with status 2 on setup or exec failure.
 * @par Ownership
 * The child closes unused ends and retains only the descriptors needed by Tcl.
 */
static void launch(pid_t parent, const int control[2], const int pulse[2],
    char *const command[]) {
    close(control[1]);
    close(pulse[0]);

    if (prctl(PR_SET_PDEATHSIG, SIGKILL) == -1 || getppid() != parent
        || signal(SIGINT, SIG_IGN) == SIG_ERR || signal(SIGTERM, SIG_IGN) == SIG_ERR
        || fcntl(control[0], F_SETFD, 0) == -1 || fcntl(pulse[1], F_SETFD, 0) == -1) {
        fputs("tclllama-server: hostSetupFailed\n", stderr);
        _exit(2);
    }
    execvp(command[0], command);
    fputs("tclllama-server: interpreterUnavailable\n", stderr);
    _exit(2);
}


/* ---------- Supervision ---------- */

/**
 * @brief Enforce foreground deadlines and collect the host.
 * @param[in] host Child PID owned by this launcher.
 * @param[in] control Write end of the stop pipe, consumed here.
 * @param[in] pulse Read end of the pulse pipe, consumed here.
 * @return Child success or startup failure, or 3 for abnormal exit or watchdog action.
 * @par Processing flow
 * P1. Observe exit, operator stop and the applicable watchdog deadline.
 * P2. Read readiness and pulses without depending on the Tcl event loop.
 * P3. Terminate an unresponsive generation and wait for collection.
 * @par Execution cycle
 * Runs once per launch, polling in intervals of at most POLL_MS until exit.
 */
static int supervise(pid_t host, int control, int pulse) {
    int64_t last = monotonic_ms();
    int64_t stop_at = 0;
    int ready = 0;
    int status;
    const char *failure = "watchdogFailure";

    while (last >= 0) {
        // --- P1. Observe exit, signal and time limits
        pid_t observed = waitpid(host, &status, WNOHANG);
        if (observed == host) {
            if (control >= 0) {
                close(control);
            }
            close(pulse);
            if (WIFEXITED(status) && (WEXITSTATUS(status) == 0 || WEXITSTATUS(status) == 2)) {
                return WEXITSTATUS(status);
            }
            fputs("tclllama-server: escalated host collected\n", stderr);
            return 3;
        }
        if (observed < 0 && errno != EINTR) {
            if (control >= 0) {
                close(control);
            }
            close(pulse);
            fputs("tclllama-server: host collection unconfirmed\n", stderr);
            return 3;
        }
        int64_t now = monotonic_ms();
        if (now < 0) {
            break;
        }
        if (control >= 0 && stop_requested) {
            close(control);
            control = -1;
            stop_at = now;
        }
        if (control < 0 && now - stop_at >= STOP_MS) {
            failure = "hostStopTimeout";
            break;
        }
        if (control >= 0 && now - last >= (ready ? QUIET_MS : START_MS)) {
            failure = ready ? "hostPulseTimeout" : "hostStartupTimeout";
            break;
        }

        // --- P2. Receive readiness and activity on the private pipe
        struct pollfd event = {pulse, POLLIN, 0};
        int polled = poll(&event, 1, POLL_MS);
        if (polled < 0 && errno != EINTR) {
            break;
        }
        if (polled > 0 && (event.revents & POLLIN)) {
            char bytes[128];
            ssize_t count = read(pulse, bytes, sizeof(bytes));
            if (count > 0) {
                if (memchr(bytes, 'R', (size_t)count) != NULL) {
                    ready = 1;
                }
                if (ready) {
                    last = now;
                }
            }
        } else if (polled > 0) {
            // A closed pulse pipe can precede process exit during Tcl finalization.
            poll(NULL, 0, POLL_MS);
        }
    }

    // --- P3. Collect the failed process generation
    if (control >= 0) {
        close(control);
    }
    close(pulse);
    kill(host, SIGKILL);
    pid_t collected;
    do {
        collected = waitpid(host, &status, 0);
    } while (collected < 0 && errno == EINTR);
    fprintf(stderr, "tclllama-server: %s; %s\n", failure,
        collected == host ? "host collected" : "host collection unconfirmed");
    return 3;
}

/**
 * @brief Provide the relocation-safe foreground entry point.
 * @param[in] argc Argument count.
 * @param[in] argv Launcher name followed by service options.
 * @return See the file usage contract.
 * @par Processing flow
 * P1. Resolve the Tcl script and prepare process control.
 * P2. Fork a fresh Tcl host and supervise it.
 */
int main(int argc, char *argv[]) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("usage: tclllama-server [--config path] [--set key value ...]");
        return 0;
    }

    // --- P1. Resolve the installation and prepare private control pipes
    char script[PATH_MAX];
    ssize_t length = readlink("/proc/self/exe", script, sizeof(script) - 1);
    if (length <= 0 || (size_t)length >= sizeof(script) - 1) {
        fputs("tclllama-server: executablePathUnavailable\n", stderr);
        return 2;
    }
    script[length] = '\0';
    char *name = strrchr(script, '/');
    static const char entry[] = "server_cli.tcl";
    if (name == NULL || sizeof(script) - (size_t)(name + 1 - script) < sizeof(entry)) {
        fputs("tclllama-server: scriptPathUnavailable\n", stderr);
        return 2;
    }
    memcpy(name + 1, entry, sizeof(entry));

    struct sigaction action = {.sa_handler = request_stop};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGTERM, &action, NULL) == -1 || sigaction(SIGINT, &action, NULL) == -1
        || signal(SIGCHLD, SIG_DFL) == SIG_ERR) {
        fputs("tclllama-server: stopSignalUnavailable\n", stderr);
        return 2;
    }
    char **command = calloc((size_t)argc + 4, sizeof(*command));
    if (command == NULL) {
        fputs("tclllama-server: argumentAllocationFailed\n", stderr);
        return 2;
    }
    int control[2];
    int pulse[2];
    if (pipe2(control, O_CLOEXEC) == -1) {
        free(command);
        fputs("tclllama-server: controlPipeUnavailable\n", stderr);
        return 2;
    }
    if (pipe2(pulse, O_CLOEXEC) == -1) {
        close(control[0]);
        close(control[1]);
        free(command);
        fputs("tclllama-server: pulsePipeUnavailable\n", stderr);
        return 2;
    }
    char control_descriptor[32];
    char pulse_descriptor[32];
    snprintf(control_descriptor, sizeof(control_descriptor), "%d", control[0]);
    snprintf(pulse_descriptor, sizeof(pulse_descriptor), "%d", pulse[1]);
    char *interpreter = getenv("TCLLLAMA_SERVER_TCLSH");
    command[0] = interpreter != NULL && *interpreter != '\0' ? interpreter : "tclsh";
    command[1] = script;
    command[2] = control_descriptor;
    command[3] = pulse_descriptor;
    memcpy(command + 4, argv + 1, (size_t)argc * sizeof(*argv));

    // --- P2. Start the host and retain only the supervisor ends
    pid_t parent = getpid();
    pid_t host = fork();
    if (host == 0) {
        launch(parent, control, pulse, command);
    }
    free(command);
    close(control[0]);
    close(pulse[1]);
    if (host < 0) {
        close(control[1]);
        close(pulse[0]);
        fputs("tclllama-server: forkFailed\n", stderr);
        return 2;
    }
    return supervise(host, control[1], pulse[0]);
}
