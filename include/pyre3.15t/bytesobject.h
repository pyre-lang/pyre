/* `bytes`.
 *
 * One of the headers `Python.h` includes; an extension includes only
 * `Python.h`. The exported entry points are declared together in
 * `pyre_decl.h`, which is generated.
 */
#ifndef PYRE_BYTESOBJECT_H
#define PYRE_BYTESOBJECT_H

#ifdef __cplusplus
extern "C" {
#endif
/* bytes. */

/* A `bytes` mirror carries its payload at the end of its own block:
   `ob_sval` has room for `ob_size + 1` elements and ends in a NUL.  The payload
   may be written only until the object is first read as a value.  `ob_shash` is
   -1 and `ob_sstate` 0 up to that point. */
typedef struct {
    PyObject_VAR_HEAD
    Py_hash_t ob_shash;
    int ob_sstate;
    char ob_sval[1];
} PyBytesObject;

#define PyBytes_GET_SIZE(op) PyBytes_Size((PyObject *)(op))

#ifdef __cplusplus
}
#endif

#endif /* !PYRE_BYTESOBJECT_H */
