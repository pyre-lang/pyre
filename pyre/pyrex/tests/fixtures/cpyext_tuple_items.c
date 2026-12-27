/* The tuple item array an extension reads and writes without a call.

   `PyTuple_GET_ITEM` is an lvalue -- cffi's `realize_c_type.c` writes
   `(CTypeDescrObject **)&PyTuple_GET_ITEM(fargs, 0)` -- and `PyTuple_SET_ITEM`
   beside it is the plain assignment: it overwrites a filled slot, takes the
   value's reference, and gives back nothing.  `ffi_obj.c
   _ffi_callback_decorator` leans on all of that at once, which is the shape
   `borrow_swap` below is.

   Every expectation was taken from CPython 3.14.6 running the same script
   against this same fixture. */

#include <Python.h>

/* Read slot 0 through the address of the slot, which is what an extension
   takes when it wants to pass the slot along by reference. */
static PyObject *first_through_address(PyObject *self, PyObject *tuple)
{
    PyObject **slot;

    (void)self;
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "tuple expected");
        return NULL;
    }
    if (PyTuple_GET_SIZE(tuple) < 1) {
        PyErr_SetString(PyExc_IndexError, "empty");
        return NULL;
    }
    slot = &PyTuple_GET_ITEM(tuple, 0);
    return Py_NewRef(*slot);
}

/* Every slot, read one at a time, as a list. */
static PyObject *items(PyObject *self, PyObject *tuple)
{
    Py_ssize_t i;
    PyObject *out;

    (void)self;
    out = PyList_New(0);
    if (out == NULL) {
        return NULL;
    }
    for (i = 0; i < PyTuple_GET_SIZE(tuple); i++) {
        if (PyList_Append(out, PyTuple_GET_ITEM(tuple, i)) < 0) {
            Py_DECREF(out);
            return NULL;
        }
    }
    return out;
}

/* `_ffi_callback_decorator`'s shape: slot 1 is read, a borrowed object is put
   in its place for the length of one call, and the old value is put back.
   Neither write owns what it stores.

   Answers with what the reader saw and what slot 1 read from C while the
   substitute was in place; the caller checks the tuple afterwards. */
static PyObject *borrow_swap(PyObject *self, PyObject *args)
{
    PyObject *outer, *fn, *reader, *old, *seen, *result;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOO", &outer, &fn, &reader)) {
        return NULL;
    }
    old = PyTuple_GET_ITEM(outer, 1);
    PyTuple_SET_ITEM(outer, 1, fn);
    seen = PyObject_CallFunctionObjArgs(reader, outer, NULL);
    result = seen == NULL ? NULL
                          : Py_BuildValue("(OO)", seen, PyTuple_GET_ITEM(outer, 1));
    Py_XDECREF(seen);
    PyTuple_SET_ITEM(outer, 1, old);
    return result;
}

/* `PyTuple_SetItem` over a slot that already holds something: the new value's
   reference is taken and the old one given back. */
static PyObject *set_twice(PyObject *self, PyObject *args)
{
    PyObject *first, *second, *tuple;

    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &first, &second)) {
        return NULL;
    }
    tuple = PyTuple_New(1);
    if (tuple == NULL) {
        return NULL;
    }
    if (PyTuple_SetItem(tuple, 0, Py_NewRef(first)) < 0) {
        Py_DECREF(tuple);
        return NULL;
    }
    if (PyTuple_SetItem(tuple, 0, Py_NewRef(second)) < 0) {
        Py_DECREF(tuple);
        return NULL;
    }
    return tuple;
}

/* A slot written after C has taken the array's address is read through it. */
static PyObject *address_then_set(PyObject *self, PyObject *value)
{
    PyObject **slot, *tuple, *read;

    (void)self;
    tuple = PyTuple_New(1);
    if (tuple == NULL) {
        return NULL;
    }
    slot = &PyTuple_GET_ITEM(tuple, 0);
    if (PyTuple_SetItem(tuple, 0, Py_NewRef(value)) < 0) {
        Py_DECREF(tuple);
        return NULL;
    }
    read = Py_NewRef(*slot);
    Py_DECREF(tuple);
    return read;
}

/* The argument tuple itself, kept past the call that passed it. */
static PyObject *own_args(PyObject *self, PyObject *args)
{
    (void)self;
    return Py_NewRef(args);
}

/* A slot nothing has written yet, and the size around it. */
static PyObject *unwritten(PyObject *self, PyObject *ignored)
{
    PyObject *tuple = PyTuple_New(3), *item;
    Py_ssize_t size;

    (void)self;
    (void)ignored;
    if (tuple == NULL) {
        return NULL;
    }
    item = PyTuple_GetItem(tuple, 1);
    size = PyTuple_Size(tuple);
    if (item != NULL || PyErr_Occurred() || PyTuple_GET_ITEM(tuple, 2) != NULL
        || !PyTuple_CheckExact(tuple)) {
        Py_DECREF(tuple);
        PyErr_SetString(PyExc_AssertionError, "an unwritten slot is not NULL");
        return NULL;
    }
    Py_DECREF(tuple);
    return PyLong_FromSsize_t(size);
}

/* Give `item` to a tuple that dies before anything reads it as a value. */
static PyObject *build_and_drop(PyObject *self, PyObject *item)
{
    PyObject *tuple = PyTuple_New(2);

    (void)self;
    if (tuple == NULL) {
        return NULL;
    }
    PyTuple_SET_ITEM(tuple, 0, Py_NewRef(item));
    Py_DECREF(tuple);
    Py_RETURN_NONE;
}

/* A `bytes` written after it went into its tuple. */
static PyObject *write_after_store(PyObject *self, PyObject *ignored)
{
    PyObject *tuple = PyTuple_New(1);
    PyObject *text = PyBytes_FromStringAndSize(NULL, 3);

    (void)self;
    (void)ignored;
    if (tuple == NULL || text == NULL || PyTuple_SetItem(tuple, 0, text) < 0) {
        Py_XDECREF(tuple);
        return NULL;
    }
    memcpy(PyBytes_AS_STRING(PyTuple_GET_ITEM(tuple, 0)), "abc", 3);
    return tuple;
}

/* `PyTuple_SetItem` on a tuple the interpreter has read. */
static PyObject *set_after_use(PyObject *self, PyObject *args)
{
    PyObject *tuple, *shown, *item;
    int stored;

    (void)self;
    if (!PyArg_ParseTuple(args, "O", &item)) {
        return NULL;
    }
    tuple = PyTuple_Pack(1, item);
    shown = tuple == NULL ? NULL : PyObject_Repr(tuple);
    if (shown == NULL) {
        Py_XDECREF(tuple);
        return NULL;
    }
    Py_DECREF(shown);
    stored = PyTuple_SetItem(tuple, 0, Py_NewRef(item));
    if (stored < 0) {
        Py_DECREF(tuple);
        return NULL;
    }
    return tuple;
}

/* `_PyTuple_Resize` of a tuple of `args`' items, the new slots filled with
   None.  A failure has to leave the variable NULL. */
static PyObject *resize(PyObject *self, PyObject *args)
{
    PyObject *source, *tuple;
    Py_ssize_t size, length, i;

    (void)self;
    if (!PyArg_ParseTuple(args, "On", &source, &size)) {
        return NULL;
    }
    if (!PyTuple_Check(source)) {
        tuple = Py_NewRef(source);
        length = 0;
    } else {
        length = PyTuple_GET_SIZE(source);
        tuple = PyTuple_New(length);
        if (tuple == NULL) {
            return NULL;
        }
        for (i = 0; i < length; i++) {
            PyTuple_SET_ITEM(tuple, i, Py_NewRef(PyTuple_GET_ITEM(source, i)));
        }
    }
    if (_PyTuple_Resize(&tuple, size) < 0) {
        if (tuple != NULL) {
            PyErr_SetString(PyExc_AssertionError, "the variable is not NULL");
        }
        return NULL;
    }
    for (i = length; i < size; i++) {
        if (PyTuple_GET_ITEM(tuple, i) != NULL) {
            Py_DECREF(tuple);
            PyErr_SetString(PyExc_AssertionError, "a new slot is not NULL");
            return NULL;
        }
        PyTuple_SET_ITEM(tuple, i, Py_NewRef(Py_None));
    }
    return tuple;
}

/* `_PyTuple_Resize` of `args`' own item, which something else refers to. */
static PyObject *resize_shared(PyObject *self, PyObject *args)
{
    PyObject *tuple;
    Py_ssize_t size;

    (void)self;
    if (!PyArg_ParseTuple(args, "On", &tuple, &size)) {
        return NULL;
    }
    Py_INCREF(tuple);
    return _PyTuple_Resize(&tuple, size) < 0 ? NULL : tuple;
}

/* A tuple whose slots nobody wrote, and whether slot `index` of a tuple is
   NULL. */
static PyObject *empty_slots(PyObject *self, PyObject *size)
{
    (void)self;
    return PyTuple_New(PyLong_AsSsize_t(size));
}

static PyObject *slot_is_null(PyObject *self, PyObject *args)
{
    PyObject *tuple;
    Py_ssize_t index;

    (void)self;
    if (!PyArg_ParseTuple(args, "On", &tuple, &index)) {
        return NULL;
    }
    return PyBool_FromLong(PyTuple_GET_ITEM(tuple, index) == NULL);
}

/* An instance of a `tuple` subclass out of `tp_alloc`, its slots written by
   the caller -- `tuple_subtype_new`. */
static PyObject *alloc_subclass(PyObject *self, PyObject *args)
{
    PyObject *type, *item, *made;

    (void)self;
    if (!PyArg_ParseTuple(args, "O!O", &PyType_Type, &type, &item)) {
        return NULL;
    }
    made = ((PyTypeObject *)type)->tp_alloc((PyTypeObject *)type, 2);
    if (made == NULL) {
        return NULL;
    }
    PyTuple_SET_ITEM(made, 0, Py_NewRef(item));
    PyTuple_SET_ITEM(made, 1, Py_NewRef(item));
    return made;
}

/* A `tuple` subclass whose items are wider than a pointer: a block has all the
   room `tp_basicsize` and `tp_itemsize` ask for. */
#define WIDE_ITEM 64
#define WIDE_BLOCKS 64
#define WIDE_LENGTH 5

static PyTypeObject WideType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_tuple_items.Wide",
    .tp_itemsize = WIDE_ITEM,
    .tp_base = &PyTuple_Type,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject *wide_blocks(PyObject *self, PyObject *item)
{
    PyObject *blocks[WIDE_BLOCKS];
    const Py_ssize_t slots = WIDE_LENGTH * sizeof(PyObject *);
    Py_ssize_t i, j, made, overlaps = 0;

    (void)self;
    for (made = 0; made < WIDE_BLOCKS; made++) {
        blocks[made] = WideType.tp_alloc(&WideType, WIDE_LENGTH);
        if (blocks[made] == NULL) {
            break;
        }
        for (i = 0; i < WIDE_LENGTH; i++) {
            PyTuple_SET_ITEM(blocks[made], i, Py_NewRef(item));
        }
    }
    for (i = 0; i < made; i++) {
        memset((char *)blocks[i] + WideType.tp_basicsize + slots, (int)i + 1,
               WIDE_LENGTH * WIDE_ITEM - slots);
    }
    for (i = 0; i < made; i++) {
        char *items = (char *)blocks[i] + WideType.tp_basicsize;
        for (j = slots; j < WIDE_LENGTH * WIDE_ITEM; j++) {
            overlaps += items[j] != (char)(i + 1);
        }
        for (j = 0; j < WIDE_LENGTH; j++) {
            overlaps += PyTuple_GET_ITEM(blocks[i], j) != item;
        }
    }
    for (i = 0; i < made; i++) {
        Py_DECREF(blocks[i]);
    }
    return made < WIDE_BLOCKS ? NULL : PyLong_FromSsize_t(overlaps);
}

/* How many slices of a tuple nothing has read yet come out wrong.  The slice
   is the first use of the tuple as a value.  The length changes from round to
   round, so that memory is collected at each point of the call. */
static PyObject *slice_unread(PyObject *self, PyObject *item)
{
    long wrong = 0;
    int round;

    (void)self;
    for (round = 0; round < 200000; round++) {
        Py_ssize_t index, length = 4 + round % 13;
        PyObject *slice, *tuple = PyTuple_New(length);

        if (tuple == NULL)
            return NULL;
        for (index = 0; index < length; index++) {
            Py_INCREF(item);
            PyTuple_SET_ITEM(tuple, index, item);
        }
        slice = PyTuple_GetSlice(tuple, 1, 3);
        Py_DECREF(tuple);
        if (slice == NULL)
            return NULL;
        wrong += PyTuple_GET_SIZE(slice) != 2 || PyTuple_GET_ITEM(slice, 1) != item;
        Py_DECREF(slice);
    }
    return PyLong_FromLong(wrong);
}

/* Call `callback` while buffers of the object allocator hold bytes that are no
   object, and answer how many of the bytes changed. */
static PyObject *call_beside_buffers(PyObject *self, PyObject *callback)
{
    enum { BUFFERS = 64 };
    unsigned char *buffers[BUFFERS];
    PyObject *result;
    long changed = 0;
    int i, j;

    (void)self;
    for (i = 0; i < BUFFERS; i++) {
        buffers[i] = (unsigned char *)PyObject_Malloc(i + 1);
        if (buffers[i] == NULL) {
            while (i-- > 0)
                PyObject_Free(buffers[i]);
            return PyErr_NoMemory();
        }
        memset(buffers[i], 0xab, i + 1);
    }
    result = PyObject_CallNoArgs(callback);
    for (i = 0; i < BUFFERS; i++) {
        for (j = 0; j <= i; j++)
            changed += buffers[i][j] != 0xab;
        PyObject_Free(buffers[i]);
    }
    if (result == NULL)
        return NULL;
    Py_DECREF(result);
    return PyLong_FromLong(changed);
}

/* Slot `index` of a list, after every way to read it answered alike. */
static PyObject *list_slot(PyObject *self, PyObject *args)
{
    PyObject *list, *item;
    Py_ssize_t index;

    (void)self;
    if (!PyArg_ParseTuple(args, "On", &list, &index)) {
        return NULL;
    }
    item = PyList_GetItem(list, index);
    if (item == NULL) {
        return NULL;
    }
    if (item != PyList_GetItem(list, index) || item != PyList_GET_ITEM(list, index)
        || item != PySequence_Fast_GET_ITEM(list, index)
        || item != PySequence_Fast_ITEMS(list)[index]) {
        PyErr_SetString(PyExc_AssertionError, "two reads of a slot differ");
        return NULL;
    }
    return Py_NewRef(item);
}

/* `PyList_SetItem` of a slot of a list. */
static PyObject *list_store(PyObject *self, PyObject *args)
{
    PyObject *list, *item;
    Py_ssize_t index;

    (void)self;
    if (!PyArg_ParseTuple(args, "OnO", &list, &index, &item)) {
        return NULL;
    }
    if (PyList_SetItem(list, index, Py_NewRef(item)) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

/* A new list of `size` slots, `item` in the first and the rest as they are. */
static PyObject *list_partly(PyObject *self, PyObject *args)
{
    PyObject *list, *item;
    Py_ssize_t size, i;

    (void)self;
    if (!PyArg_ParseTuple(args, "On", &item, &size)) {
        return NULL;
    }
    list = PyList_New(size);
    if (list == NULL) {
        return NULL;
    }
    if (Py_SIZE(list) != size) {
        Py_DECREF(list);
        PyErr_SetString(PyExc_AssertionError, "a new list has another ob_size");
        return NULL;
    }
    for (i = 0; i < size; i++) {
        if (PyList_GET_ITEM(list, i) != NULL || PyErr_Occurred()) {
            Py_DECREF(list);
            PyErr_SetString(PyExc_AssertionError, "a new slot is not NULL");
            return NULL;
        }
    }
    if (size > 0) {
        PyList_SET_ITEM(list, 0, Py_NewRef(item));
    }
    return list;
}

/* Whether the array C took from a list is still its array after `callback`. */
static PyObject *array_kept(PyObject *self, PyObject *args)
{
    PyObject *list, *callback, *result, *first, **array;

    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &list, &callback)) {
        return NULL;
    }
    array = PySequence_Fast_ITEMS(list);
    first = array[0];
    result = PyObject_CallNoArgs(callback);
    if (result == NULL) {
        return NULL;
    }
    Py_DECREF(result);
    return PyBool_FromLong(array == PySequence_Fast_ITEMS(list) && array[0] == first);
}

/* A tuple that calls `mourner` when it dies. */
static PyObject *mourner = NULL;

static void mourned_dealloc(PyObject *self)
{
    PyObject *callback = mourner;

    mourner = NULL;
    if (callback != NULL) {
        PyObject *result = PyObject_CallNoArgs(callback);

        if (result == NULL) {
            PyErr_WriteUnraisable(callback);
        }
        Py_XDECREF(result);
        Py_DECREF(callback);
    }
    Py_TYPE(self)->tp_free(self);
}

static PyTypeObject MournedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_tuple_items.Mourned",
    .tp_itemsize = sizeof(PyObject *),
    .tp_base = &PyTuple_Type,
    .tp_dealloc = mourned_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

/* Put one of those in slot 0 of a list. */
static PyObject *store_mourned(PyObject *self, PyObject *args)
{
    PyObject *list, *callback, *item;

    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &list, &callback)) {
        return NULL;
    }
    item = MournedType.tp_alloc(&MournedType, 1);
    if (item == NULL) {
        return NULL;
    }
    PyTuple_SET_ITEM(item, 0, Py_NewRef(Py_None));
    if (PyList_SetItem(list, 0, item) < 0) {
        return NULL;
    }
    mourner = Py_NewRef(callback);
    Py_RETURN_NONE;
}

/* A tuple of `size` slots that nothing but this call ever sees. */
static PyObject *drop_tuple(PyObject *self, PyObject *size)
{
    PyObject *tuple = PyTuple_New(PyLong_AsSsize_t(size));

    (void)self;
    if (tuple == NULL) {
        return NULL;
    }
    Py_DECREF(tuple);
    Py_RETURN_NONE;
}

/* A tuple type with a field of its own, and the size of a new one. */
static PyTypeObject TaggedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_tuple_items.Tagged",
    .tp_basicsize = sizeof(PyTupleObject) + sizeof(void *),
    .tp_itemsize = sizeof(PyObject *),
    .tp_base = &PyTuple_Type,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject *tagged_size(PyObject *self, PyObject *size)
{
    PyObject *tuple = TaggedType.tp_alloc(&TaggedType, PyLong_AsSsize_t(size));
    Py_ssize_t length;

    (void)self;
    if (tuple == NULL) {
        return NULL;
    }
    length = PyTuple_Size(tuple);
    Py_DECREF(tuple);
    return length < 0 ? NULL : PyLong_FromSsize_t(length);
}

static PyMethodDef methods[] = {
    {"list_slot", list_slot, METH_VARARGS, NULL},
    {"list_store", list_store, METH_VARARGS, NULL},
    {"list_partly", list_partly, METH_VARARGS, NULL},
    {"array_kept", array_kept, METH_VARARGS, NULL},
    {"store_mourned", store_mourned, METH_VARARGS, NULL},
    {"own_args", own_args, METH_VARARGS, NULL},
    {"unwritten", unwritten, METH_NOARGS, NULL},
    {"build_and_drop", build_and_drop, METH_O, NULL},
    {"write_after_store", write_after_store, METH_NOARGS, NULL},
    {"set_after_use", set_after_use, METH_VARARGS, NULL},
    {"resize", resize, METH_VARARGS, NULL},
    {"drop_tuple", drop_tuple, METH_O, NULL},
    {"tagged_size", tagged_size, METH_O, NULL},
    {"resize_shared", resize_shared, METH_VARARGS, NULL},
    {"empty_slots", empty_slots, METH_O, NULL},
    {"slot_is_null", slot_is_null, METH_VARARGS, NULL},
    {"alloc_subclass", alloc_subclass, METH_VARARGS, NULL},
    {"wide_blocks", wide_blocks, METH_O, NULL},
    {"slice_unread", slice_unread, METH_O, NULL},
    {"call_beside_buffers", call_beside_buffers, METH_O, NULL},
    {"first_through_address", first_through_address, METH_O, NULL},
    {"items", items, METH_O, NULL},
    {"borrow_swap", borrow_swap, METH_VARARGS, NULL},
    {"set_twice", set_twice, METH_VARARGS, NULL},
    {"address_then_set", address_then_set, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "cpyext_tuple_items", NULL, -1, methods,
};

PyMODINIT_FUNC PyInit_cpyext_tuple_items(void)
{
    if (PyType_Ready(&TaggedType) < 0) {
        return NULL;
    }
    if (PyType_Ready(&WideType) < 0 || PyType_Ready(&MournedType) < 0) {
        return NULL;
    }
    return PyModule_Create(&module);
}
