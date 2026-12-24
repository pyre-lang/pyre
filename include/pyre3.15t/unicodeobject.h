/* `str`.
 *
 * One of the headers `Python.h` includes; an extension includes only
 * `Python.h`. The exported entry points are declared together in
 * `pyre_decl.h`, which is generated.
 */
#ifndef PYRE_UNICODEOBJECT_H
#define PYRE_UNICODEOBJECT_H

#ifdef __cplusplus
extern "C" {
#endif
/* str. */

/* The canonical representation, PEP 393.
 *
 * `state` is a byte per field rather than bit fields.  The code points may be
 * written only until the object is first read as a value, which is when
 * `_pyre_realized` stops being 0. */
typedef struct {
    PyObject_HEAD
    Py_ssize_t length;
    Py_hash_t hash;
    struct {
        unsigned char interned;
        unsigned char kind;
        unsigned char compact;
        unsigned char ascii;
        unsigned char _pyre_realized;
    } state;
} PyASCIIObject;

typedef struct {
    PyASCIIObject _base;
    Py_ssize_t utf8_length;
    char *utf8;
} PyCompactUnicodeObject;

typedef struct {
    PyCompactUnicodeObject _base;
    union {
        void *any;
        Py_UCS1 *latin1;
        Py_UCS2 *ucs2;
        Py_UCS4 *ucs4;
    } data;
} PyUnicodeObject;

#define PyUnicode_1BYTE_KIND 1
#define PyUnicode_2BYTE_KIND 2
#define PyUnicode_4BYTE_KIND 4

#define _PyPyre_ASCII(op) ((PyASCIIObject *)(op))

/* The code points of a compact string follow its structure, which is the
   shorter one when they are ASCII. */
static inline void *_PyPyre_UnicodeData(PyObject *op)
{
    if (!_PyPyre_ASCII(op)->state.compact) {
        return ((PyUnicodeObject *)op)->data.any;
    }
    if (_PyPyre_ASCII(op)->state.ascii) {
        return (void *)((PyASCIIObject *)op + 1);
    }
    return (void *)((PyCompactUnicodeObject *)op + 1);
}

static inline Py_UCS4 _PyPyre_UnicodeMaxCharValue(PyObject *op)
{
    if (_PyPyre_ASCII(op)->state.ascii) {
        return 0x7fU;
    }
    if (_PyPyre_ASCII(op)->state.kind == PyUnicode_1BYTE_KIND) {
        return 0xffU;
    }
    if (_PyPyre_ASCII(op)->state.kind == PyUnicode_2BYTE_KIND) {
        return 0xffffU;
    }
    return 0x10ffffU;
}

/* Each of these reads the fields of a `str`, and has an exported function of
   the same name for a caller that cannot. */
#define PyUnicode_GET_LENGTH(op) ((Py_ssize_t)_PyPyre_ASCII(op)->length)
#define PyUnicode_KIND(op) ((int)_PyPyre_ASCII(op)->state.kind)
#define PyUnicode_DATA(op) _PyPyre_UnicodeData((PyObject *)(op))
#define PyUnicode_IS_ASCII(op) ((unsigned int)_PyPyre_ASCII(op)->state.ascii)
#define PyUnicode_IS_COMPACT(op) ((unsigned int)_PyPyre_ASCII(op)->state.compact)
#define PyUnicode_IS_COMPACT_ASCII(op) \
    (PyUnicode_IS_ASCII(op) && PyUnicode_IS_COMPACT(op))
#define PyUnicode_MAX_CHAR_VALUE(op) \
    _PyPyre_UnicodeMaxCharValue((PyObject *)(op))

#define PyUnicode_1BYTE_DATA(op) ((Py_UCS1 *)PyUnicode_DATA(op))
#define PyUnicode_2BYTE_DATA(op) ((Py_UCS2 *)PyUnicode_DATA(op))
#define PyUnicode_4BYTE_DATA(op) ((Py_UCS4 *)PyUnicode_DATA(op))

static inline void _PyPyre_UnicodeWrite(int kind, void *data,
                                        Py_ssize_t index, Py_UCS4 value)
{
    if (kind == PyUnicode_1BYTE_KIND) {
        ((Py_UCS1 *)data)[index] = (Py_UCS1)value;
    } else if (kind == PyUnicode_2BYTE_KIND) {
        ((Py_UCS2 *)data)[index] = (Py_UCS2)value;
    } else {
        ((Py_UCS4 *)data)[index] = value;
    }
}
#define PyUnicode_WRITE(kind, data, index, value) \
    _PyPyre_UnicodeWrite((int)(kind), (void *)(data), (index), (Py_UCS4)(value))

static inline Py_UCS4 _PyPyre_UnicodeRead(int kind, const void *data,
                                          Py_ssize_t index)
{
    if (kind == PyUnicode_1BYTE_KIND) {
        return ((const Py_UCS1 *)data)[index];
    }
    if (kind == PyUnicode_2BYTE_KIND) {
        return ((const Py_UCS2 *)data)[index];
    }
    return ((const Py_UCS4 *)data)[index];
}
#define PyUnicode_READ(kind, data, index) \
    _PyPyre_UnicodeRead((int)(kind), (const void *)(data), (index))

#define PyUnicode_READ_CHAR(op, index) \
    PyUnicode_READ(PyUnicode_KIND(op), PyUnicode_DATA(op), (index))

/* Every string is ready, so the backward-compatible check is the constant its
   reference declaration is. */
#define PyUnicode_READY(op) ((void)(op), 0)

/* `PyUnicodeWriter_Format` is written here rather than exported: it is
   variadic, and the format engine it needs already sits in `pyre_format.h`.
   The formatted string is written into the writer and then given up. */
static inline int PyUnicodeWriter_Format(PyUnicodeWriter *writer,
                                         const char *format, ...)
{
    va_list vargs;
    va_start(vargs, format);
    PyObject *formatted = PyUnicode_FromFormatV(format, vargs);
    va_end(vargs);
    if (formatted == NULL) {
        return -1;
    }
    int written = PyUnicodeWriter_WriteStr(writer, formatted);
    Py_DECREF(formatted);
    return written;
}

/* The encoding the filesystem paths are decoded with.  It is always `utf-8`
   here, and it is a data symbol rather than a call because an extension reads
   it as one -- cffi compares it against a literal. */
PyAPI_DATA(const char *) Py_FileSystemDefaultEncoding;

#ifdef __cplusplus
}
#endif

#endif /* !PYRE_UNICODEOBJECT_H */
