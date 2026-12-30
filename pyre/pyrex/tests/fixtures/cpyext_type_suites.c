/* The suites of a type made from a spec, and the flags that say how a `match`
   statement classifies its instances. */

#include <Python.h>

static Py_ssize_t two(PyObject *self)
{
    return 2;
}

static PyObject *item(PyObject *self, Py_ssize_t index)
{
    if (index < 0 || index >= 2) {
        PyErr_SetNone(PyExc_IndexError);
        return NULL;
    }
    return PyLong_FromSsize_t(index + 1);
}

static PyObject *subscript(PyObject *self, PyObject *key)
{
    return Py_NewRef(key);
}

static PySequenceMethods sequence = {.sq_length = two, .sq_item = item};
static PyMappingMethods mapping = {.mp_length = two, .mp_subscript = subscript};

/* Has the sequence slots and does not claim to be a sequence. */
static PyTypeObject IndexedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_suites.Indexed",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = PyType_GenericNew,
    .tp_as_sequence = &sequence,
};

static PyTypeObject SequenceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_suites.Sequence",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_SEQUENCE,
    .tp_new = PyType_GenericNew,
    .tp_as_sequence = &sequence,
};

static PyTypeObject MappingType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_suites.Mapping",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_MAPPING,
    .tp_new = PyType_GenericNew,
    .tp_as_mapping = &mapping,
};

static PySendResult send(PyObject *self, PyObject *arg, PyObject **result)
{
    *result = Py_NewRef(arg);
    return PYGEN_RETURN;
}

static PyAsyncMethods awaited = {.am_await = PyObject_SelfIter, .am_send = send};
static PyAsyncMethods awaited_own;

static PyTypeObject AwaitedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_suites.Awaited",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = PyType_GenericNew,
    .tp_as_async = &awaited,
};

/* Has a suite of its own, with nothing in it. */
static PyTypeObject AwaitedOwnType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_type_suites.AwaitedOwn",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &AwaitedType,
    .tp_as_async = &awaited_own,
};

/* Whether the suite of a type has `am_await` and `am_send`. */
static PyObject *async_suite(PyObject *module, PyObject *arg)
{
    PyAsyncMethods *suite = ((PyTypeObject *)arg)->tp_as_async;
    return Py_BuildValue("(NN)",
                         PyBool_FromLong(suite != NULL && suite->am_await != NULL),
                         PyBool_FromLong(suite != NULL && suite->am_send != NULL));
}

static PyType_Slot no_slots[] = {{0, NULL}};

static PyType_Spec derived_spec = {
    .name = "cpyext_type_suites.Derived",
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = no_slots,
};

static PyObject *derive(PyObject *module, PyObject *bases)
{
    return PyType_FromSpecWithBases(&derived_spec, bases);
}

/* Whether a type names the suite of its base, and whether it has `sq_item`. */
static PyObject *sequence_suite(PyObject *module, PyObject *arg)
{
    PyTypeObject *type = (PyTypeObject *)arg;
    PySequenceMethods *suite = type->tp_as_sequence;
    return Py_BuildValue("(NN)",
                         PyBool_FromLong(suite == type->tp_base->tp_as_sequence),
                         PyBool_FromLong(suite != NULL && suite->sq_item == item));
}

/* `Py_TPFLAGS_SEQUENCE` and `Py_TPFLAGS_MAPPING` as C reads them. */
static PyObject *pattern_flags(PyObject *module, PyObject *arg)
{
    unsigned long flags = ((PyTypeObject *)arg)->tp_flags;
    return Py_BuildValue("(NN)", PyBool_FromLong((flags & Py_TPFLAGS_SEQUENCE) != 0),
                         PyBool_FromLong((flags & Py_TPFLAGS_MAPPING) != 0));
}

static PyMethodDef functions[] = {
    {"derive", derive, METH_O, NULL},
    {"sequence_suite", sequence_suite, METH_O, NULL},
    {"pattern_flags", pattern_flags, METH_O, NULL},
    {"async_suite", async_suite, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static int exec_module(PyObject *module)
{
    if (PyType_Ready(&IndexedType) < 0) return -1;
    if (PyType_Ready(&SequenceType) < 0) return -1;
    if (PyType_Ready(&MappingType) < 0) return -1;
    if (PyType_Ready(&AwaitedType) < 0) return -1;
    if (PyType_Ready(&AwaitedOwnType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Indexed", (PyObject *)&IndexedType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Sequence", (PyObject *)&SequenceType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Mapping", (PyObject *)&MappingType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Awaited", (PyObject *)&AwaitedType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "AwaitedOwn", (PyObject *)&AwaitedOwnType) < 0) return -1;
    return 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, exec_module},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    .m_name = "cpyext_type_suites",
    .m_methods = functions,
    .m_slots = module_slots,
};

PyMODINIT_FUNC PyInit_cpyext_type_suites(void)
{
    return PyModuleDef_Init(&moduledef);
}
