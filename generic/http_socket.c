/**
 * ========================================================================
 * @file http_socket.c
 * @brief Confirm synchronous abortive release of a retired HTTP socket.
 * Project: Tcl-Llama
 * Module: Private HTTP transport driver
 * Public API: Tclllamahttpsocket_Init exports an internal Tcl command.
 * Dependencies: Tcl 8.6 Stubs; Linux IPv4 TCP for the command.
 * Usage: The HTTP transport loads this module from its package directory.
 * Lifecycle: Tcl manages the channel and its descriptor throughout.
 * Restrictions: Bare, exclusively owned channels in the current interpreter.
 * ========================================================================
 */
#ifdef __linux__
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#endif

#include <tcl.h>

/* ========================================================================
 * Module: HTTP socket release
 * Description: End a retired TCP connection without waiting for peer reads.
 * Public API: Tclllamahttpsocket_Init.
 * Internal groups: Linux abort and per-interpreter registration.
 * State: No retained descriptors or channel references.
 * Dependencies: Tcl Stubs and Linux connect(AF_UNSPEC).
 * Lifecycle: One synchronous operation per call from the HTTP owner.
 * Restrictions: No channel transfer, stack, duplicate fd or shared registration.
 * ========================================================================
 */

#ifdef __linux__
/**
 * @brief Implement ::tclllama::http::abortSocket channel for a retired peer.
 * @param[in] data Unused client data.
 * @param[in,out] interp Interpreter that exclusively owns the channel.
 * @param[in] objc Argument count, including the command.
 * @param[in] objv Borrowed Tcl arguments.
 * @retval TCL_OK Empty result after disconnect and verified close.
 * @retval TCL_ERROR Invalid channel, POSIX error or failed close confirmation.
 * @pre HTTP permanently retired the peer and removed its channel callbacks.
 * @par Ownership
 * The socket handle is borrowed from Tcl. Only the Tcl driver closes it.
 * @par Processing flow
 * P1. Validate the channel and identify its descriptor.
 * P2. Disconnect TCP, cancel asynchronous flush and ask Tcl to close.
 * P3. Confirm removal of the original descriptor and channel registration.
 */
static int abort_socket(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    ClientData handle;
    Tcl_Channel channel;
    struct sockaddr address = {.sa_family = AF_UNSPEC};
    struct sockaddr_storage local_address;
    socklen_t local_size = sizeof(local_address);
    struct stat original;
    struct stat current;
    const char *name;
    int mode;
    int fd;
    int status;
    (void)data;

    // --- P1. Accept only a private, unstacked IPv4 TCP peer
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "channel");
        return TCL_ERROR;
    }
    name = Tcl_GetString(objv[1]);
    channel = Tcl_GetChannel(interp, name, &mode);
    if (channel == NULL) {
        return TCL_ERROR;
    }
    if (mode != (TCL_READABLE | TCL_WRITABLE) || Tcl_GetTopChannel(channel) != channel
        || Tcl_IsChannelShared(channel) || strcmp(Tcl_GetChannelType(channel)->typeName, "tcp")
        || Tcl_GetChannelHandle(channel, TCL_WRITABLE, &handle) != TCL_OK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("private TCP peer channel required", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "HTTP", "CHANNEL", NULL);
        return TCL_ERROR;
    }
    fd = (int)(intptr_t)handle;
    if (fstat(fd, &original) < 0
        || getsockname(fd, (struct sockaddr *)&local_address, &local_size) < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(Tcl_PosixError(interp), -1));
        return TCL_ERROR;
    }
    if (local_address.ss_family != AF_INET) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("IPv4 peer channel required", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "HTTP", "CHANNEL", NULL);
        return TCL_ERROR;
    }

    // --- P2. End TCP before allowing Tcl to flush synchronously
    if (connect(fd, &address, sizeof(address)) < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(Tcl_PosixError(interp), -1));
        return TCL_ERROR;
    }
    if (Tcl_SetChannelOption(interp, channel, "-blocking", "1") != TCL_OK) {
        return TCL_ERROR;
    }
    // The disconnected socket rejects a flush. Tcl discards queued output on that error.
    (void)Tcl_UnregisterChannel(interp, channel);

    // --- P3. Check physical ownership even if the expected flush error was reported
    status = fstat(fd, &current);
    if ((status < 0 && errno != EBADF)
        || (status == 0 && current.st_dev == original.st_dev && current.st_ino == original.st_ino)
        || Tcl_GetChannel(interp, name, NULL) != NULL) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("abortive socket close unconfirmed", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "HTTP", "UNCONFIRMED", NULL);
        return TCL_ERROR;
    }
    Tcl_ResetResult(interp);
    return TCL_OK;
}
#endif

/**
 * @brief Initialize the private Tcl HTTP socket module.
 * @param[in,out] interp Interpreter loading the module.
 * @retval TCL_OK Initialization succeeded. Linux provides abortSocket.
 * @retval TCL_ERROR Tcl Stubs initialization failed.
 * @par Side effects
 * Linux registers ::tclllama::http::abortSocket in the caller's HTTP namespace.
 */
DLLEXPORT int Tclllamahttpsocket_Init(Tcl_Interp *interp) {
    if (Tcl_InitStubs(interp, "8.6", 0) == NULL) {
        return TCL_ERROR;
    }
#ifdef __linux__
    Tcl_CreateObjCommand(interp, "::tclllama::http::abortSocket", abort_socket, NULL, NULL);
#endif
    return TCL_OK;
}
