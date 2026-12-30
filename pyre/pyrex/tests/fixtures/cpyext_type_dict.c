/* The namespace an extension reads and writes through `tp_dict`: the sequence
   `__Pyx_setup_reduce` runs on every Cython extension type, which renames
   `__reduce_cython__` to `__reduce__` by writing one key and deleting the
   other. */
#include "Python.h"
#include <string.h>

/* ── a type built from a spec, and one readied as a static ──────────── */

static PyObject *declared(PyObject *self, PyObject *unused)
{
    (void)self;
    (void)unused;
    return PyUnicode_FromString("declared on the type");
}

static PyObject *receiver(PyObject *self, PyObject *unused)
{
    (void)unused;
    return PyUnicode_FromString(self ? Py_TYPE(self)->tp_name : "NULL");
}

static PyMethodDef subject_methods[] = {
    {"declared", declared, METH_NOARGS, NULL},
    {"__reduce_cython__", declared, METH_NOARGS, NULL},
    {"receiver", receiver, METH_NOARGS | METH_STATIC, NULL},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot subject_slots[] = {
    {Py_tp_methods, (void *)subject_methods},
    {Py_tp_doc, (void *)"Subject(x, /)\n--\n\ndocumented"},
    {0, NULL},
};

static PyType_Spec subject_spec = {
    "cpyext_type_dict.Subject",
    sizeof(PyObject),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    subject_slots,
};

static PyTypeObject StaticType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Static",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = subject_methods,
    /* A static type that declares no constructor cannot be instantiated
       (`type_ready_set_new`), and the script below builds one. */
    .tp_new = PyType_GenericNew,
};

/* ── what the field answers with ────────────────────────────────────── */

/* The type's own namespace, handed back so Python can compare it against what
   `type.__dict__` reports. */
/* Every entry point below reads `tp_dict` straight out of the block, so the
   argument has to be a type before the read rather than after it. */
static PyTypeObject *as_type(PyObject *object)
{
    if (PyType_Check(object)) {
        return (PyTypeObject *)object;
    }
    PyErr_SetString(PyExc_TypeError, "not a type");
    return NULL;
}

static PyObject *type_dict(PyObject *self, PyObject *object)
{
    PyTypeObject *type = as_type(object);
    PyObject *dict;
    (void)self;
    if (type == NULL) {
        return NULL;
    }
    dict = type->tp_dict;
    if (dict == NULL) {
        PyErr_SetString(PyExc_AssertionError, "tp_dict is NULL");
        return NULL;
    }
    return Py_NewRef(dict);
}

/* Whether the field is a dict carrying `name`, without going through the type
   -- the read `__Pyx_setup_reduce` makes before it writes. */
static PyObject *declares(PyObject *self, PyObject *args)
{
    PyObject *object;
    PyTypeObject *type;
    const char *name;
    PyObject *found;
    (void)self;
    if (!PyArg_ParseTuple(args, "Os", &object, &name)) {
        return NULL;
    }
    type = as_type(object);
    if (type == NULL) {
        return NULL;
    }
    if (!PyDict_Check(type->tp_dict)) {
        PyErr_SetString(PyExc_AssertionError, "tp_dict is not a dict");
        return NULL;
    }
    found = PyDict_GetItemString(type->tp_dict, name);
    if (found == NULL && PyErr_Occurred()) {
        return NULL;
    }
    return PyLong_FromLong(found != NULL);
}

/* `__Pyx__SetItemOnTypeDict` verbatim: the write, then the report that the
   namespace changed. */
static PyObject *set_on_type_dict(PyObject *self, PyObject *args)
{
    PyObject *object;
    PyTypeObject *type;
    PyObject *key;
    PyObject *value;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOO", &object, &key, &value)) {
        return NULL;
    }
    type = as_type(object);
    if (type == NULL) {
        return NULL;
    }
    if (PyDict_SetItem(type->tp_dict, key, value) < 0) {
        return NULL;
    }
    PyType_Modified(type);
    Py_RETURN_NONE;
}

/* `__Pyx__DelItemOnTypeDict` verbatim. */
static PyObject *del_from_type_dict(PyObject *self, PyObject *args)
{
    PyObject *object;
    PyTypeObject *type;
    PyObject *key;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &object, &key)) {
        return NULL;
    }
    type = as_type(object);
    if (type == NULL) {
        return NULL;
    }
    if (PyDict_DelItem(type->tp_dict, key) < 0) {
        return NULL;
    }
    PyType_Modified(type);
    Py_RETURN_NONE;
}

/* The rename itself, as one call: what every Cython module does to each of its
   extension types before the module finishes loading. */
static PyObject *rename_on_type_dict(PyObject *self, PyObject *args)
{
    PyObject *object;
    PyTypeObject *type;
    PyObject *from;
    PyObject *to;
    PyObject *value;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOO", &object, &from, &to)) {
        return NULL;
    }
    type = as_type(object);
    if (type == NULL) {
        return NULL;
    }
    value = PyObject_GetAttr(object, from);
    if (value == NULL) {
        return NULL;
    }
    if (PyDict_SetItem(type->tp_dict, to, value) < 0) {
        Py_DECREF(value);
        return NULL;
    }
    Py_DECREF(value);
    if (PyDict_DelItem(type->tp_dict, from) < 0) {
        return NULL;
    }
    PyType_Modified(type);
    Py_RETURN_NONE;
}

static PyObject *answer_method(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    return PyUnicode_FromString("method");
}

static PyObject *answer_repr(PyObject *self)
{
    (void)self;
    return PyUnicode_FromString("slot");
}

static PyObject *answer_call(PyObject *self, PyObject *args, PyObject *kwargs)
{
    (void)self;
    (void)args;
    (void)kwargs;
    return PyUnicode_FromString("slot");
}

static PyObject *answer_getset(PyObject *self, void *closure)
{
    (void)self;
    (void)closure;
    return PyUnicode_FromString("getset");
}

static PyMethodDef plain_methods[] = {
    {"__repr__", answer_method, METH_NOARGS, NULL},
    {"__call__", answer_method, METH_VARARGS, NULL},
    {"both", answer_method, METH_NOARGS, NULL},
    {"given", answer_method, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyMethodDef coexist_methods[] = {
    {"__repr__", answer_method, METH_NOARGS | METH_COEXIST, NULL},
    {"__call__", answer_method, METH_VARARGS | METH_COEXIST, NULL},
    {"given", answer_method, METH_NOARGS | METH_COEXIST, NULL},
    {NULL, NULL, 0, NULL},
};

static PyMethodDef child_methods[] = {
    {"__repr__", answer_method, METH_NOARGS, NULL},
    {"__call__", answer_method, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef both_getset[] = {
    {"both", answer_getset, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject Slotted = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Slotted",
    .tp_basicsize = sizeof(PyObject),
    .tp_repr = answer_repr,
    .tp_call = answer_call,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Slotted(x, /)\n--\n\ndocumented",
    .tp_methods = plain_methods,
    .tp_getset = both_getset,
    .tp_new = PyType_GenericNew,
};

static PyTypeObject Coexist = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Coexist",
    .tp_basicsize = sizeof(PyObject),
    .tp_repr = answer_repr,
    .tp_call = answer_call,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = coexist_methods,
    .tp_new = PyType_GenericNew,
};

static PyTypeObject Child = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Child",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &Slotted,
    .tp_methods = child_methods,
};

static PyTypeObject Bare = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Bare",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &Slotted,
};

static PyTypeObject Filled = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.Filled",
    .tp_basicsize = sizeof(PyObject),
    .tp_repr = answer_repr,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Filled(x, /)\n--\n\ndocumented",
    .tp_methods = plain_methods,
    .tp_getset = both_getset,
    .tp_new = PyType_GenericNew,
};

static PyTypeObject FilledCoexist = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_dict.FilledCoexist",
    .tp_basicsize = sizeof(PyObject),
    .tp_repr = answer_repr,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = coexist_methods,
    .tp_new = PyType_GenericNew,
};

static int supply_dict(PyTypeObject *type)
{
    PyObject *dict;
    PyObject *value;

    dict = PyDict_New();
    if (dict == NULL) {
        return -1;
    }
    value = PyUnicode_FromString("supplied");
    if (value == NULL) {
        Py_DECREF(dict);
        return -1;
    }
    if (PyDict_SetItemString(dict, "given", value) < 0
        || PyDict_SetItemString(dict, "both", value) < 0
        || PyDict_SetItemString(dict, "extra", value) < 0
        || PyDict_SetItemString(dict, "__repr__", value) < 0
        || PyDict_SetItemString(dict, "__doc__", value) < 0
        || PyDict_SetItemString(dict, "__module__", value) < 0) {
        Py_DECREF(value);
        Py_DECREF(dict);
        return -1;
    }
    Py_DECREF(value);
    type->tp_dict = dict;
    return 0;
}

/* What the three accessors answer for a C function: that it is one, its flags
   and its receiver. */
static PyObject *function_parts(PyObject *self, PyObject *function)
{
    PyObject *receiver;
    int flags;
    (void)self;
    if (!PyCFunction_Check(function)) {
        Py_RETURN_NONE;
    }
    flags = PyCFunction_GetFlags(function);
    if (flags == -1 && PyErr_Occurred()) {
        return NULL;
    }
    receiver = PyCFunction_GetSelf(function);
    return Py_BuildValue("(iO)", flags, receiver ? receiver : Py_None);
}

/* Calls the function behind `function` itself, with `argument` alone. */
static PyObject *call_function_of(PyObject *self, PyObject *args)
{
    PyObject *function;
    PyObject *argument;
    PyCFunction call;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &function, &argument)) {
        return NULL;
    }
    call = PyCFunction_GetFunction(function);
    if (call == NULL) {
        return NULL;
    }
    return ((_PyCFunctionFastWithKeywords)(void (*)(void))call)(
        PyCFunction_GetSelf(function), &argument, 1, NULL);
}

static Py_hash_t seven(PyObject *self)
{
    (void)self;
    return 7;
}

static PyObject *no_order(PyObject *self, PyObject *other, int operation)
{
    (void)self;
    (void)other;
    (void)operation;
    Py_RETURN_NOTIMPLEMENTED;
}

#define HASH_TYPE(NAME, ...)                                      \
    static PyTypeObject NAME = {                                  \
        PyVarObject_HEAD_INIT(NULL, 0)                            \
        .tp_name = "cpyext_type_dict." #NAME,                     \
        .tp_basicsize = sizeof(PyObject),                         \
        .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,     \
        .tp_new = PyType_GenericNew,                              \
        __VA_ARGS__                                               \
    }

HASH_TYPE(Hashed, .tp_hash = seven);
HASH_TYPE(Refused, .tp_hash = PyObject_HashNotImplemented);
HASH_TYPE(Compared, .tp_richcompare = no_order);
HASH_TYPE(HashedCompared, .tp_hash = seven, .tp_richcompare = no_order);
HASH_TYPE(HashedChild, .tp_base = &Hashed);
HASH_TYPE(RefusedChild, .tp_base = &Hashed, .tp_hash = PyObject_HashNotImplemented);
HASH_TYPE(ComparedChild, .tp_base = &Hashed, .tp_richcompare = no_order);

static PyObject *hash_slot(PyObject *self, PyObject *object)
{
    PyTypeObject *type = as_type(object);
    (void)self;
    if (type == NULL) {
        return NULL;
    }
    return PyUnicode_FromString(
        type->tp_hash == seven ? "seven"
        : type->tp_hash == PyObject_HashNotImplemented ? "refused"
        : type->tp_hash == NULL ? "null" : "other");
}

HASH_TYPE(OddKey, .tp_hash = seven);
HASH_TYPE(OddDict, .tp_hash = seven);

/* Readies a type whose `tp_dict` has a key that is no `str`, or is a list. */
static PyObject *supply(PyObject *self, PyObject *key)
{
    PyTypeObject *type = key == Py_None ? &OddDict : &OddKey;
    (void)self;
    type->tp_dict = key == Py_None ? PyList_New(0) : PyDict_New();
    if (type->tp_dict == NULL) {
        return NULL;
    }
    if (key != Py_None && PyDict_SetItem(type->tp_dict, key, key) < 0) {
        return NULL;
    }
    if (PyType_Ready(type) < 0) {
        return NULL;
    }
    return Py_NewRef(type);
}

static PyMethodDef methods[] = {
    {"type_dict", type_dict, METH_O, NULL},
    {"declares", declares, METH_VARARGS, NULL},
    {"set_on_type_dict", set_on_type_dict, METH_VARARGS, NULL},
    {"del_from_type_dict", del_from_type_dict, METH_VARARGS, NULL},
    {"rename_on_type_dict", rename_on_type_dict, METH_VARARGS, NULL},
    {"function_parts", function_parts, METH_O, NULL},
    {"call_function_of", call_function_of, METH_VARARGS, NULL},
    {"hash_slot", hash_slot, METH_O, NULL},
    {"supply", supply, METH_O, NULL},
    {NULL, NULL, 0, NULL}};

static int type_dict_exec(PyObject *module)
{
    PyObject *made;
    made = PyType_FromModuleAndSpec(module, &subject_spec, NULL);
    if (made == NULL) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "Subject", made) < 0) {
        Py_DECREF(made);
        return -1;
    }
    Py_DECREF(made);
    if (PyType_Ready(&StaticType) < 0) {
        return -1;
    }
    if (supply_dict(&Filled) < 0 || supply_dict(&FilledCoexist) < 0) {
        return -1;
    }
    if (PyType_Ready(&Slotted) < 0) {
        return -1;
    }
    if (PyType_Ready(&Coexist) < 0) {
        return -1;
    }
    if (PyType_Ready(&Child) < 0) {
        return -1;
    }
    if (PyType_Ready(&Bare) < 0) {
        return -1;
    }
    if (PyType_Ready(&Filled) < 0) {
        return -1;
    }
    if (PyType_Ready(&FilledCoexist) < 0) {
        return -1;
    }
    {
        PyTypeObject *hashes[] = {
            &Hashed, &Refused, &Compared, &HashedCompared,
            &HashedChild, &RefusedChild, &ComparedChild,
        };
        size_t index;
        for (index = 0; index < sizeof(hashes) / sizeof(*hashes); index++) {
            const char *name;
            if (PyType_Ready(hashes[index]) < 0) {
                return -1;
            }
            name = strchr(hashes[index]->tp_name, '.') + 1;
            if (PyModule_AddObjectRef(module, name, (PyObject *)hashes[index]) < 0) {
                return -1;
            }
        }
    }
    /* Steals the reference PyObject_HEAD_INIT starts the static with. */
    if (PyModule_AddObject(module, "Slotted", (PyObject *)&Slotted) < 0) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "Coexist", (PyObject *)&Coexist) < 0) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "Child", (PyObject *)&Child) < 0) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "Bare", (PyObject *)&Bare) < 0) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "Filled", (PyObject *)&Filled) < 0) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, "FilledCoexist", (PyObject *)&FilledCoexist) < 0) {
        return -1;
    }
    return PyModule_AddObjectRef(module, "Static", (PyObject *)&StaticType);
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void *)type_dict_exec},
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "cpyext_type_dict",
    "pyre cpyext type namespace module",
    0,
    methods,
    slots,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC
PyInit_cpyext_type_dict(void)
{
    return PyModuleDef_Init(&moduledef);
}
