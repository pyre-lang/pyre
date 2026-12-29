/* A multi-phase (PEP 489) extension exercising the canonical `str`
   representation: the kind/data pair, the read and write macros, and the
   allocate-then-fill shape `PyUnicode_New` exists for. */

#include <Python.h>

static struct PyModuleDef moduledef;

/* The exception an entry point left behind, as `(type name, message)`. */
static PyObject *pending(void)
{
    PyObject *value = PyErr_GetRaisedException();
    if (value == NULL) {
        Py_RETURN_NONE;
    }
    PyObject *text = PyObject_Str(value);
    PyObject *pair = Py_BuildValue("(sO)", Py_TYPE(value)->tp_name,
                                   text == NULL ? Py_None : text);
    Py_XDECREF(text);
    Py_DECREF(value);
    return pair;
}

/* The shape a real extension uses: measure the input, allocate a string wide
   enough for it, then fill it through the caller's own pointer. */
static PyObject *u_escape(PyObject *self, PyObject *arg)
{
    (void)self;
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "escape() wants a str");
        return NULL;
    }
    if (PyUnicode_READY(arg) < 0) {
        return NULL;
    }
    Py_ssize_t length = PyUnicode_GET_LENGTH(arg);
    int in_kind = PyUnicode_KIND(arg);
    const void *in_data = PyUnicode_DATA(arg);
    Py_UCS4 maxchar = 0;
    Py_ssize_t out_length = 0;
    for (Py_ssize_t index = 0; index < length; index++) {
        Py_UCS4 point = PyUnicode_READ(in_kind, in_data, index);
        if (point > maxchar) {
            maxchar = point;
        }
        out_length += point == '<' ? 4 : 1;
    }
    if (out_length == length) {
        /* Nothing to escape: hand back the argument itself. */
        Py_INCREF(arg);
        return arg;
    }
    PyObject *out = PyUnicode_New(out_length, maxchar);
    if (out == NULL) {
        return NULL;
    }
    int out_kind = PyUnicode_KIND(out);
    void *out_data = PyUnicode_DATA(out);
    Py_ssize_t at = 0;
    for (Py_ssize_t index = 0; index < length; index++) {
        Py_UCS4 point = PyUnicode_READ(in_kind, in_data, index);
        if (point == '<') {
            PyUnicode_WRITE(out_kind, out_data, at++, '&');
            PyUnicode_WRITE(out_kind, out_data, at++, 'l');
            PyUnicode_WRITE(out_kind, out_data, at++, 't');
            PyUnicode_WRITE(out_kind, out_data, at++, ';');
        }
        else {
            PyUnicode_WRITE(out_kind, out_data, at++, point);
        }
    }
    return out;
}

/* `(kind, is_ascii, max_char_value, length)` for a string. */
static PyObject *u_shape(PyObject *self, PyObject *arg)
{
    (void)self;
    return Py_BuildValue("(iIIn)", PyUnicode_KIND(arg), PyUnicode_IS_ASCII(arg),
                         PyUnicode_MAX_CHAR_VALUE(arg), PyUnicode_GET_LENGTH(arg));
}

/* The typed `*_DATA` casts, chosen by the kind the string reports. */
static PyObject *u_first_point(PyObject *self, PyObject *arg)
{
    (void)self;
    if (PyUnicode_GET_LENGTH(arg) < 1) {
        PyErr_SetString(PyExc_ValueError, "first_point() wants a non-empty str");
        return NULL;
    }
    Py_UCS4 point;
    switch (PyUnicode_KIND(arg)) {
    case PyUnicode_1BYTE_KIND:
        point = PyUnicode_1BYTE_DATA(arg)[0];
        break;
    case PyUnicode_2BYTE_KIND:
        point = PyUnicode_2BYTE_DATA(arg)[0];
        break;
    default:
        point = PyUnicode_4BYTE_DATA(arg)[0];
        break;
    }
    if (point != PyUnicode_READ_CHAR(arg, 0)) {
        PyErr_SetString(PyExc_SystemError, "typed data disagrees with READ_CHAR");
        return NULL;
    }
    return PyLong_FromUnsignedLong(point);
}

/* The entry-point spellings of the same read and write. */
static PyObject *u_reverse(PyObject *self, PyObject *arg)
{
    (void)self;
    Py_ssize_t length = PyUnicode_GetLength(arg);
    if (length < 0) {
        return NULL;
    }
    PyObject *out = PyUnicode_New(length, 0x10ffff);
    if (out == NULL) {
        return NULL;
    }
    for (Py_ssize_t index = 0; index < length; index++) {
        Py_UCS4 point = PyUnicode_ReadChar(arg, length - 1 - index);
        if (point == (Py_UCS4)-1 && PyErr_Occurred()) {
            Py_DECREF(out);
            return NULL;
        }
        if (PyUnicode_WriteChar(out, index, point) < 0) {
            Py_DECREF(out);
            return NULL;
        }
    }
    return out;
}

/* An out-of-range index on either accessor raises IndexError. */
static PyObject *u_out_of_range(PyObject *self, PyObject *arg)
{
    (void)self;
    (void)arg;
    PyObject *text = PyUnicode_FromString("ab");
    if (text == NULL) {
        return NULL;
    }
    if (PyUnicode_ReadChar(text, 2) != (Py_UCS4)-1 || !PyErr_Occurred()) {
        Py_DECREF(text);
        PyErr_SetString(PyExc_SystemError, "ReadChar accepted an out-of-range index");
        return NULL;
    }
    PyErr_Clear();
    if (PyUnicode_WriteChar(text, -1, 'x') != -1 || !PyErr_Occurred()) {
        Py_DECREF(text);
        PyErr_SetString(PyExc_SystemError, "WriteChar accepted a negative index");
        return NULL;
    }
    PyErr_Clear();
    Py_DECREF(text);
    Py_RETURN_TRUE;
}

/* `PyUnicode_New` rejects what it cannot represent. */
static PyObject *u_rejects(PyObject *self, PyObject *arg)
{
    (void)self;
    (void)arg;
    if (PyUnicode_New(-1, 0x7f) != NULL || !PyErr_Occurred()) {
        PyErr_SetString(PyExc_SystemError, "PyUnicode_New accepted a negative size");
        return NULL;
    }
    PyObject *size = pending();
    if (PyUnicode_New(1, 0x110000) != NULL || !PyErr_Occurred()) {
        Py_XDECREF(size);
        PyErr_SetString(PyExc_SystemError, "PyUnicode_New accepted maxchar past U+10FFFF");
        return NULL;
    }
    PyObject *maxchar = pending();
    Py_ssize_t length = 0;
    if (PyUnicode_AsUTF8AndSize(arg, &length) != NULL || length != -1) {
        Py_XDECREF(size);
        Py_XDECREF(maxchar);
        PyErr_SetString(PyExc_SystemError, "AsUTF8AndSize accepted something that is not a string");
        return NULL;
    }
    return Py_BuildValue("(NNN)", size, maxchar, pending());
}

/* A string being filled that something else already names, and one of a type
   derived from `str`: neither is the caller's to write. */
static PyObject *u_write_shared(PyObject *self, PyObject *derived)
{
    (void)self;
    PyObject *text = PyUnicode_New(1, 0x7f);
    if (text == NULL) {
        return NULL;
    }
    PyObject *second = Py_NewRef(text);
    int written = PyUnicode_WriteChar(text, 0, 'x');
    PyObject *shared = pending();
    Py_DECREF(second);
    if (written != -1 || PyUnicode_WriteChar(text, 0, 'x') != 0) {
        Py_DECREF(text);
        Py_XDECREF(shared);
        PyErr_SetString(PyExc_SystemError, "the second reference did not decide the write");
        return NULL;
    }
    Py_DECREF(text);
    PyUnicode_WriteChar(derived, 0, 'x');
    return Py_BuildValue("(NN)", shared, pending());
}

/* The width is fixed when the string is made, so a write of a code point
   wider than it holds is refused rather than cut down.  Both halves happen
   here: a string is modifiable only while nothing else names it. */
static PyObject *u_new_and_write(PyObject *self, PyObject *args)
{
    (void)self;
    Py_ssize_t length;
    unsigned long maxchar;
    unsigned long value;
    if (!PyArg_ParseTuple(args, "nkk", &length, &maxchar, &value)) {
        return NULL;
    }
    PyObject *text = PyUnicode_New(length, (Py_UCS4)maxchar);
    if (text == NULL) {
        return NULL;
    }
    for (Py_ssize_t index = 0; index < length; index++) {
        Py_UCS4 point = index == 0 ? (Py_UCS4)value : (Py_UCS4)'x';
        if (PyUnicode_WriteChar(text, index, point) < 0) {
            Py_DECREF(text);
            return NULL;
        }
    }
    return text;
}

/* The first unit stored through PyUnicode_DATA, where nothing measures it. */
static PyObject *u_new_and_store(PyObject *self, PyObject *args)
{
    (void)self;
    Py_ssize_t length;
    unsigned long maxchar;
    unsigned long value;
    if (!PyArg_ParseTuple(args, "nkk", &length, &maxchar, &value)) {
        return NULL;
    }
    PyObject *text = PyUnicode_New(length, (Py_UCS4)maxchar);
    if (text == NULL) {
        return NULL;
    }
    int kind = PyUnicode_KIND(text);
    void *data = PyUnicode_DATA(text);
    for (Py_ssize_t index = 0; index < length; index++) {
        Py_UCS4 point = index == 0 ? (Py_UCS4)value : (Py_UCS4)'x';
        PyUnicode_WRITE(kind, data, index, point);
    }
    return text;
}

/* The same string as the item of a list or of a tuple. */
static PyObject *u_new_in_list(PyObject *self, PyObject *args)
{
    PyObject *text = u_new_and_store(self, args);
    PyObject *list = text == NULL ? NULL : PyList_New(1);
    if (list == NULL) {
        Py_XDECREF(text);
        return NULL;
    }
    if (PyList_SetItem(list, 0, text) < 0) {
        Py_DECREF(list);
        return NULL;
    }
    return list;
}

/* Put the string the other arguments describe in place of a list's first item. */
static PyObject *u_store_in_list(PyObject *self, PyObject *args)
{
    PyObject *list;
    unsigned int maxchar, value;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "O!nII", &PyList_Type, &list, &size, &maxchar, &value)) {
        return NULL;
    }
    PyObject *units = Py_BuildValue("(nII)", size, maxchar, value);
    PyObject *text = units == NULL ? NULL : u_new_and_store(self, units);
    Py_XDECREF(units);
    if (text == NULL || PyList_SetItem(list, 0, text) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *u_new_in_tuple(PyObject *self, PyObject *args)
{
    PyObject *text = u_new_and_store(self, args);
    PyObject *tuple = text == NULL ? NULL : PyTuple_New(1);
    if (tuple == NULL) {
        Py_XDECREF(text);
        return NULL;
    }
    if (PyTuple_SetItem(tuple, 0, text) < 0) {
        Py_DECREF(tuple);
        return NULL;
    }
    return tuple;
}

/* The class of what one list call raises for a string whose first unit is
 * `value`, in the role `call` names; None for a call that succeeds. */
static PyObject *u_list_calls(PyObject *self, PyObject *args)
{
    const char *call;
    unsigned int value;
    if (!PyArg_ParseTuple(args, "sI", &call, &value)) {
        return NULL;
    }
    PyObject *units = Py_BuildValue("(nII)", (Py_ssize_t)3, 0x10ffffu, value);
    PyObject *text = units == NULL ? NULL : u_new_and_store(self, units);
    PyObject *list = text == NULL ? NULL : PyList_New(0);
    Py_XDECREF(units);
    if (list == NULL) {
        Py_XDECREF(text);
        return NULL;
    }
    int failed = -1;
    if (strcmp(call, "size") == 0) {
        failed = PyList_Size(text) < 0;
    } else if (strcmp(call, "append to") == 0) {
        failed = PyList_Append(text, Py_None) < 0;
    } else if (strcmp(call, "append") == 0) {
        failed = PyList_Append(list, text) < 0;
    } else if (strcmp(call, "append to None") == 0) {
        failed = PyList_Append(Py_None, text) < 0;
    } else if (strcmp(call, "extend by") == 0) {
        failed = PyList_Extend(list, text) < 0;
    } else if (strcmp(call, "set a slice to") == 0) {
        failed = PyList_SetSlice(list, 0, 0, text) < 0;
    }
    Py_DECREF(text);
    Py_DECREF(list);
    if (failed < 0) {
        PyErr_SetString(PyExc_LookupError, call);
        return NULL;
    }
    if (!failed) {
        Py_RETURN_NONE;
    }
    PyObject *raised = PyErr_GetRaisedException();
    if (raised == NULL) {
        PyErr_SetString(PyExc_AssertionError, "a failed list call raised nothing");
        return NULL;
    }
    PyObject *type = Py_NewRef((PyObject *)Py_TYPE(raised));
    Py_DECREF(raised);
    return type;
}

/* A write to a string the interpreter already holds. */
static PyObject *u_write_used(PyObject *self, PyObject *arg)
{
    (void)self;
    if (PyUnicode_WriteChar(arg, 0, 'x') < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

/* Neither accessor takes anything but a string, and saying so is what
   `PyErr_BadArgument` is for. */
static PyObject *u_not_a_string(PyObject *self, PyObject *arg)
{
    (void)self;
    if (PyUnicode_ReadChar(arg, 0) != (Py_UCS4)-1 || !PyErr_Occurred()) {
        PyErr_SetString(PyExc_SystemError, "ReadChar accepted something that is not a string");
        return NULL;
    }
    PyObject *read = pending();
    if (PyUnicode_WriteChar(arg, 0, 'x') != -1 || !PyErr_Occurred()) {
        Py_XDECREF(read);
        PyErr_SetString(PyExc_SystemError, "WriteChar accepted something that is not a string");
        return NULL;
    }
    return Py_BuildValue("(NN)", read, pending());
}

/* A count of nothing names no buffer, so neither builder needs one. */
static PyObject *u_from_nothing(PyObject *self, PyObject *arg)
{
    (void)self;
    (void)arg;
    PyObject *wide = PyUnicode_FromWideChar(NULL, 0);
    if (wide == NULL) {
        return NULL;
    }
    PyObject *rows = PyList_New(0);
    if (rows == NULL || PyList_Append(rows, wide) < 0) {
        Py_DECREF(wide);
        Py_XDECREF(rows);
        return NULL;
    }
    Py_DECREF(wide);
    int kinds[] = {PyUnicode_1BYTE_KIND, PyUnicode_2BYTE_KIND, PyUnicode_4BYTE_KIND};
    for (size_t index = 0; index < sizeof(kinds) / sizeof(kinds[0]); index++) {
        PyObject *text = PyUnicode_FromKindAndData(kinds[index], NULL, 0);
        if (text == NULL || PyList_Append(rows, text) < 0) {
            Py_XDECREF(text);
            Py_DECREF(rows);
            return NULL;
        }
        Py_DECREF(text);
    }
    /* The kind is still checked, a count of nothing or not. */
    if (PyUnicode_FromKindAndData(3, NULL, 0) != NULL || !PyErr_Occurred()) {
        Py_DECREF(rows);
        PyErr_SetString(PyExc_SystemError, "PyUnicode_FromKindAndData accepted kind 3");
        return NULL;
    }
    return Py_BuildValue("(NN)", rows, pending());
}

/* An empty string whatever the widest code point asked for. */
static PyObject *u_empty(PyObject *self, PyObject *arg)
{
    (void)self;
    (void)arg;
    return PyUnicode_New(0, 0x110000);
}

/* `size` copies of `fill`, written through the canonical representation. */
static PyObject *filled(Py_ssize_t size, Py_UCS4 fill)
{
    PyObject *out = PyUnicode_New(size, fill);
    if (out == NULL) {
        return NULL;
    }
    int kind = PyUnicode_KIND(out);
    void *data = PyUnicode_DATA(out);
    for (Py_ssize_t index = 0; index < size; index++) {
        PyUnicode_WRITE(kind, data, index, fill);
    }
    return out;
}

/* A new string handed to another entry point instead of being returned: two of
   them at once, so the second conversion happens while the first is live. */
static PyObject *u_pairs(PyObject *self, PyObject *arg)
{
    (void)self;
    (void)arg;
    PyObject *dict = PyDict_New();
    if (dict == NULL) {
        return NULL;
    }
    /* The type tests and the length are answered while the string is still
       being written, so asking them does not decide its contents early. */
    PyObject *key = PyUnicode_New(2, 'k');
    if (key != NULL
        && (!PyUnicode_Check(key) || !PyUnicode_CheckExact(key)
            || PyUnicode_GET_LENGTH(key) != 2)) {
        Py_DECREF(key);
        Py_DECREF(dict);
        PyErr_SetString(PyExc_SystemError, "a string being filled reads as something else");
        return NULL;
    }
    if (key != NULL) {
        int kind = PyUnicode_KIND(key);
        void *data = PyUnicode_DATA(key);
        PyUnicode_WRITE(kind, data, 0, 'k');
        PyUnicode_WRITE(kind, data, 1, 'k');
    }
    PyObject *value = filled(3, 0x3042);
    if (key == NULL || value == NULL) {
        Py_XDECREF(key);
        Py_XDECREF(value);
        Py_DECREF(dict);
        return NULL;
    }
    int failed = PyDict_SetItem(dict, key, value);
    Py_DECREF(key);
    Py_DECREF(value);
    if (failed < 0) {
        Py_DECREF(dict);
        return NULL;
    }
    return dict;
}

/* The same, as an operand of a binary operation. */
static PyObject *u_join(PyObject *self, PyObject *arg)
{
    (void)self;
    PyObject *tail = filled(2, 0x1f363);
    if (tail == NULL) {
        return NULL;
    }
    PyObject *joined = PyNumber_Add(arg, tail);
    Py_DECREF(tail);
    return joined;
}

/* Everything C can read off a `str`, each value by its field and by the
   exported function of the same name: `(kind, ascii, points, utf8)`. */
static PyObject *u_view(PyObject *self, PyObject *arg)
{
    (void)self;
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "view() wants a str");
        return NULL;
    }
    Py_ssize_t length = PyUnicode_GET_LENGTH(arg);
    int kind = PyUnicode_KIND(arg);
    void *data = PyUnicode_DATA(arg);
    if ((PyUnicode_GetLength)(arg) != length || (PyUnicode_KIND)(arg) != kind
        || (PyUnicode_DATA)(arg) != data
        || (PyUnicode_IS_ASCII)(arg) != PyUnicode_IS_ASCII(arg)
        || (PyUnicode_MAX_CHAR_VALUE)(arg) != PyUnicode_MAX_CHAR_VALUE(arg)
        || PyUnicode_READ(kind, data, length) != 0) {
        PyErr_SetString(PyExc_SystemError, "the fields and the calls do not agree");
        return NULL;
    }
    /* The one-byte form of an ASCII string is named by both fields. */
    PyCompactUnicodeObject *wide = (PyCompactUnicodeObject *)arg;
    if (PyUnicode_IS_ASCII(arg) && !PyUnicode_IS_COMPACT(arg)
        && ((void *)wide->utf8 != data || wide->utf8_length != length)) {
        PyErr_SetString(PyExc_SystemError, "utf8 does not name the ASCII code points");
        return NULL;
    }
    Py_ssize_t size = -1;
    const char *utf8 = PyUnicode_AsUTF8AndSize(arg, &size);
    if (utf8 == NULL) {
        return NULL;
    }
    if (PyUnicode_AsUTF8(arg) != utf8 || utf8[size] != '\0'
        || (PyUnicode_IS_ASCII(arg) && (const void *)utf8 != data)) {
        PyErr_SetString(PyExc_SystemError, "the UTF-8 form is not one buffer");
        return NULL;
    }
    PyObject *points = PyList_New(length);
    if (points == NULL) {
        return NULL;
    }
    for (Py_ssize_t index = 0; index < length; index++) {
        PyObject *point = PyLong_FromUnsignedLong(PyUnicode_READ(kind, data, index));
        if (point == NULL) {
            Py_DECREF(points);
            return NULL;
        }
        PyList_SET_ITEM(points, index, point);
    }
    return Py_BuildValue("(iINy#)", kind, PyUnicode_IS_ASCII(arg), points, utf8, size);
}

/* Where the code points and the UTF-8 form sit, and whether the first are in
   the object's own block. */
static PyObject *u_addresses(PyObject *self, PyObject *arg)
{
    (void)self;
    const char *utf8 = PyUnicode_AsUTF8(arg);
    if (utf8 == NULL) {
        return NULL;
    }
    return Py_BuildValue("(NNi)", PyLong_FromVoidPtr(PyUnicode_DATA(arg)),
                         PyLong_FromVoidPtr((void *)utf8),
                         (int)PyUnicode_IS_COMPACT(arg));
}

/* `tp_alloc` for `str` or a type derived from it: empty, or given a one-byte
   buffer of its own.  `init` stamps it again with `PyObject_Init`: before the
   buffer is there when it is 1, and after when it is 2. */
static PyObject *u_alloc(PyObject *self, PyObject *args)
{
    (void)self;
    PyTypeObject *tp;
    const char *text;
    Py_ssize_t size;
    int init;
    if (!PyArg_ParseTuple(args, "O!y#i", &PyType_Type, &tp, &text, &size, &init)) {
        return NULL;
    }
    PyObject *out = tp->tp_alloc(tp, 0);
    if (out == NULL) {
        return NULL;
    }
    if (init == 1) {
        out = PyObject_Init(out, tp);
    }
    if (!PyUnicode_Check(out) || PyUnicode_CheckExact(out) != (tp == &PyUnicode_Type)
        || PyUnicode_GET_LENGTH(out) != 0) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_SystemError, "an allocated str reads as something else");
        return NULL;
    }
    if (size != 0) {
        char *data = PyMem_Malloc((size_t)size + 1);
        if (data == NULL) {
            Py_DECREF(out);
            return PyErr_NoMemory();
        }
        memcpy(data, text, (size_t)size + 1);
        ((PyUnicodeObject *)out)->data.any = data;
        ((PyASCIIObject *)out)->length = size;
        ((PyASCIIObject *)out)->state.ascii = 0;
    }
    if (init == 2) {
        out = PyObject_Init(out, tp);
    }
    return out;
}

/* A type derived from `str` whose deallocator reads the string it is taking
   down, and the last one a deallocator read. */
static char dying_utf8[64];
static Py_ssize_t dying_size = -1;
static Py_UCS4 dying_first;

static void dying_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    Py_ssize_t size = 0;
    const char *utf8 = PyUnicode_AsUTF8AndSize(self, &size);
    dying_size = -1;
    if (utf8 == NULL) {
        PyErr_Clear();
    } else if (size <= (Py_ssize_t)sizeof(dying_utf8)) {
        memcpy(dying_utf8, utf8, (size_t)size);
        dying_size = size;
    }
    dying_first = PyUnicode_GET_LENGTH(self) == 0 ? 0 : PyUnicode_READ_CHAR(self, 0);
    PyUnicode_Type.tp_dealloc(self);
    Py_DECREF(tp);
}

static PyType_Slot dying_slots[] = {
    {Py_tp_base, (void *)&PyUnicode_Type},
    {Py_tp_dealloc, (void *)dying_dealloc},
    {0, NULL},
};

static PyType_Spec dying_spec = {
    "cpyext_unicode.DyingStr",
    0,
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    dying_slots,
};

static PyObject *u_dying_type(PyObject *self, PyObject *unused)
{
    (void)self; (void)unused;
    return PyType_FromSpec(&dying_spec);
}

/* A type derived from `str` with items after its structure, whose deallocator
   releases the code points itself and ends in `tp_free`. */
static void owning_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    PyMem_Free(((PyUnicodeObject *)self)->data.any);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyType_Slot owning_slots[] = {
    {Py_tp_base, (void *)&PyUnicode_Type},
    {Py_tp_dealloc, (void *)owning_dealloc},
    {0, NULL},
};

static PyType_Spec owning_spec = {
    "cpyext_unicode.OwningStr",
    sizeof(PyUnicodeObject),
    sizeof(double),
    Py_TPFLAGS_DEFAULT,
    owning_slots,
};

static PyObject *u_owning(PyObject *self, PyObject *arg)
{
    (void)self;
    Py_ssize_t nitems = PyLong_AsSsize_t(arg);
    PyTypeObject *tp = (PyTypeObject *)PyType_FromSpec(&owning_spec);
    if (tp == NULL) {
        return NULL;
    }
    PyObject *out = tp->tp_alloc(tp, nitems);
    char *data = PyMem_Malloc(3);
    if (out == NULL || data == NULL) {
        Py_XDECREF(out);
        PyMem_Free(data);
        Py_DECREF(tp);
        return PyErr_NoMemory();
    }
    Py_ssize_t counted = Py_SIZE(out);
    double *items = (double *)((char *)out + tp->tp_basicsize);
    int zeroed = 1;
    for (Py_ssize_t index = 0; index < nitems; index++) {
        zeroed = zeroed && items[index] == 0.0;
        items[index] = (double)index + 0.5;
    }
    memcpy(data, "ab", 3);
    ((PyUnicodeObject *)out)->data.any = data;
    ((PyASCIIObject *)out)->length = 2;
    ((PyASCIIObject *)out)->state.kind = PyUnicode_1BYTE_KIND;
    ((PyASCIIObject *)out)->state.ascii = 1;
    PyObject *text = PyObject_Str(out);
    int kept = 1;
    for (Py_ssize_t index = 0; index < nitems; index++) {
        kept = kept && items[index] == (double)index + 0.5;
    }
    Py_DECREF(out);
    Py_DECREF(tp);
    return Py_BuildValue("(nNii)", counted, text, zeroed, kept);
}

/* `(utf8, first code point)`, taken so the next one is told apart. */
static PyObject *u_dying_seen(PyObject *self, PyObject *unused)
{
    (void)self; (void)unused;
    if (dying_size < 0) {
        Py_RETURN_NONE;
    }
    PyObject *seen = Py_BuildValue("(y#I)", dying_utf8, dying_size, dying_first);
    dying_size = -1;
    return seen;
}

/* A string dropped before anything read it as a value, of each width. */
static PyObject *u_unread(PyObject *self, PyObject *unused)
{
    (void)self; (void)unused;
    static const Py_UCS4 widths[] = {0x7f, 0xff, 0xffff, 0x10ffff};
    for (int index = 0; index < 4; index++) {
        PyObject *out = PyUnicode_New(3, widths[index]);
        if (out == NULL) {
            return NULL;
        }
        unsigned int compact = PyUnicode_IS_COMPACT(out);
        Py_DECREF(out);
        if (!compact) {
            PyErr_SetString(PyExc_SystemError, "a new string is not compact");
            return NULL;
        }
    }
    if (PyUnicode_New(PY_SSIZE_T_MAX, 0x10ffff) != NULL
        || !PyErr_ExceptionMatches(PyExc_MemoryError)) {
        PyErr_SetString(PyExc_SystemError, "PyUnicode_New made a string of any size");
        return NULL;
    }
    PyErr_Clear();
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"view", u_view, METH_O, "a str by its fields, its calls and its UTF-8 form"},
    {"addresses", u_addresses, METH_O, "where the code points and the UTF-8 form sit"},
    {"alloc", u_alloc, METH_VARARGS, "tp_alloc of a str"},
    {"dying_type", u_dying_type, METH_NOARGS, "a str subtype that reads itself as it dies"},
    {"dying_seen", u_dying_seen, METH_NOARGS, "what the last deallocator read"},
    {"owning", u_owning, METH_O, "a str subtype with items that frees its own code points"},
    {"unread", u_unread, METH_NOARGS, "strings dropped before they are values"},
    {"pairs", u_pairs, METH_NOARGS, "a new string as a dict key and value"},
    {"join", u_join, METH_O, "a new string as the right operand of +"},
    {"escape", u_escape, METH_O, "escape '<' through the canonical representation"},
    {"shape", u_shape, METH_O, "the kind/ascii/maxchar/length a string reports"},
    {"first_point", u_first_point, METH_O, "the first code point, read through the typed data"},
    {"reverse", u_reverse, METH_O, "reverse through PyUnicode_ReadChar/WriteChar"},
    {"out_of_range", u_out_of_range, METH_NOARGS, "the index checks of the char accessors"},
    {"rejects", u_rejects, METH_O, "what PyUnicode_New and PyUnicode_AsUTF8AndSize refuse"},
    {"empty", u_empty, METH_NOARGS, "PyUnicode_New(0, 0x110000)"},
    {"new_and_write", u_new_and_write, METH_VARARGS, "PyUnicode_New then PyUnicode_WriteChar"},
    {"new_and_store", u_new_and_store, METH_VARARGS, "PyUnicode_New then PyUnicode_WRITE"},
    {"list_calls", u_list_calls, METH_VARARGS, "what a list call raises for such a string"},
    {"new_in_list", u_new_in_list, METH_VARARGS, "new_and_store through PyList_SetItem"},
    {"store_in_list", u_store_in_list, METH_VARARGS, "new_and_store through PyList_SetItem"},
    {"new_in_tuple", u_new_in_tuple, METH_VARARGS, "new_and_store through PyTuple_SetItem"},
    {"write_used", u_write_used, METH_O, "PyUnicode_WriteChar on a string in use"},
    {"write_shared", u_write_shared, METH_O, "PyUnicode_WriteChar on a string not its own"},
    {"not_a_string", u_not_a_string, METH_O, "the type checks of the char accessors"},
    {"from_nothing", u_from_nothing, METH_NOARGS, "the builders handed a count of nothing"},
    {NULL, NULL, 0, NULL},
};

static int exec_module(PyObject *module)
{
    if (PyModule_AddIntConstant(module, "ONE_BYTE", PyUnicode_1BYTE_KIND) < 0) {
        return -1;
    }
    if (PyModule_AddIntConstant(module, "TWO_BYTE", PyUnicode_2BYTE_KIND) < 0) {
        return -1;
    }
    if (PyModule_AddIntConstant(module, "FOUR_BYTE", PyUnicode_4BYTE_KIND) < 0) {
        return -1;
    }
    return 0;
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, exec_module},
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "cpyext_unicode",
    "pyre cpyext unicode module",
    0,
    methods,
    slots,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit_cpyext_unicode(void)
{
    return PyModuleDef_Init(&moduledef);
}
