/* C types with more than one base: `tp_bases` set on a static type, the
   `bases` argument and the `Py_tp_bases` slot of a spec, and Python classes
   that list a plain class before a C type with fields of its own. */

#include <Python.h>
#include <structmember.h>

typedef struct {
    PyObject_HEAD
    long first;
    long second;
} SizedObject;

static PyObject *sized_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    SizedObject *self = (SizedObject *)type->tp_alloc(type, 0);
    if (self == NULL) return NULL;
    self->first = 11;
    self->second = 22;
    return (PyObject *)self;
}

static PyMemberDef sized_members[] = {
    {"first", T_LONG, offsetof(SizedObject, first), 0, NULL},
    {"second", T_LONG, offsetof(SizedObject, second), 0, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyTypeObject SizedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Sized",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = sized_new,
    .tp_members = sized_members,
};

/* As large as `Sized`, and unrelated to it. */
static PyTypeObject OtherSizedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.OtherSized",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = sized_new,
};

static PyObject *plain_greet(PyObject *self, PyObject *unused)
{
    return PyUnicode_FromString("plain");
}

static PyObject *plain_repr(PyObject *self)
{
    return PyUnicode_FromString("<plain repr>");
}

static PyObject *plain_index(PyObject *self)
{
    return PyLong_FromLong(7);
}

static PyNumberMethods plain_number = {.nb_index = plain_index};

static PyMethodDef plain_methods[] = {
    {"greet", plain_greet, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

/* No fields of its own: it adds nothing to the layout of `object`. */
static PyTypeObject PlainType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Plain",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_new = PyType_GenericNew,
    .tp_repr = plain_repr,
    .tp_as_number = &plain_number,
    .tp_methods = plain_methods,
};

/* `tp_bases` is filled in by the module's exec slot. */
static PyTypeObject BothType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Both",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &SizedType,
};

/* The slots that build, free and look up attributes of an instance. */
static PyObject *hooks_alloc(PyTypeObject *type, Py_ssize_t items)
{
    return PyType_GenericAlloc(type, items);
}

static void hooks_free(void *block)
{
    PyObject_Free(block);
}

static void hooks_dealloc(PyObject *self)
{
    Py_TYPE(self)->tp_free(self);
}

static int hooks_init(PyObject *self, PyObject *args, PyObject *kwds)
{
    return 0;
}

static PyObject *hooks_getattro(PyObject *self, PyObject *name)
{
    return PyObject_GenericGetAttr(self, name);
}

static int hooks_setattro(PyObject *self, PyObject *name, PyObject *value)
{
    return PyObject_GenericSetAttr(self, name, value);
}

static PyTypeObject HooksType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Hooks",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_dealloc = hooks_dealloc,
    .tp_getattro = hooks_getattro,
    .tp_setattro = hooks_setattro,
    .tp_init = hooks_init,
    .tp_alloc = hooks_alloc,
    .tp_new = PyType_GenericNew,
    .tp_free = hooks_free,
};

/* `tp_bases` is filled in by the module's exec slot. */
static PyTypeObject SizedHooksType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.SizedHooks",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &SizedType,
};

/* Not a base type. */
static PyTypeObject FinalType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Final",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
};

/* `tp_bases` names `Sized` twice, so this type never gets ready. */
static PyTypeObject BrokenType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.Broken",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_base = &SizedType,
};

static PyTypeObject BrokenChildType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_multiple_bases.BrokenChild",
    .tp_basicsize = sizeof(SizedObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_base = &BrokenType,
};

static PyType_Slot no_slots[] = {{0, NULL}};

static PyType_Spec derived_spec = {
    .name = "cpyext_multiple_bases.Derived",
    .basicsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = no_slots,
};

static PyObject *from_argument(PyObject *module, PyObject *bases)
{
    return PyType_FromSpecWithBases(&derived_spec, bases);
}

static PyObject *from_slot(PyObject *module, PyObject *bases)
{
    PyType_Slot slots[] = {{Py_tp_bases, bases}, {0, NULL}};
    PyType_Spec spec = derived_spec;
    spec.slots = slots;
    return PyType_FromSpec(&spec);
}

/* `Py_tp_base` holds an object, which need not be a type. */
static PyObject *from_base_slot(PyObject *module, PyObject *base)
{
    PyType_Slot slots[] = {{Py_tp_base, base}, {0, NULL}};
    PyType_Spec spec = derived_spec;
    spec.slots = slots;
    return PyType_FromSpec(&spec);
}

/* The argument wins over the slot. */
static PyObject *from_argument_and_slot(PyObject *module, PyObject *args)
{
    PyObject *argument, *slot;
    if (!PyArg_ParseTuple(args, "OO", &argument, &slot)) return NULL;
    PyType_Slot slots[] = {{Py_tp_bases, slot}, {0, NULL}};
    PyType_Spec spec = derived_spec;
    spec.slots = slots;
    return PyType_FromSpecWithBases(&spec, argument);
}

static PyObject *describe(PyObject *module, PyObject *arg)
{
    PyTypeObject *type = (PyTypeObject *)arg;
    return Py_BuildValue("(OOn)", type->tp_base, type->tp_bases,
                         type->tp_basicsize - (Py_ssize_t)sizeof(PyObject));
}

/* An unknown slot is reported before the bases are looked at. */
static PyObject *from_unknown_slot(PyObject *module, PyObject *bases)
{
    PyType_Slot slots[] = {{9999, NULL}, {0, NULL}};
    PyType_Spec spec = derived_spec;
    spec.slots = slots;
    return PyType_FromSpecWithBases(&spec, bases);
}

/* Whether the `tp_repr` and `nb_index` of a type are the ones of `Plain`. */
static PyObject *plain_slots(PyObject *module, PyObject *arg)
{
    PyTypeObject *type = (PyTypeObject *)arg;
    PyNumberMethods *number = type->tp_as_number;
    return Py_BuildValue("(NN)", PyBool_FromLong(type->tp_repr == plain_repr),
                         PyBool_FromLong(number != NULL && number->nb_index == plain_index));
}

static PyObject *ready_broken(PyObject *module, PyObject *unused)
{
    if (PyType_Ready(&BrokenType) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *ready_broken_child(PyObject *module, PyObject *unused)
{
    if (PyType_Ready(&BrokenChildType) < 0) return NULL;
    Py_RETURN_NONE;
}

/* Which slots of a type are the ones of `Hooks`. */
static PyObject *hooks_slots(PyObject *module, PyObject *arg)
{
    PyTypeObject *type = (PyTypeObject *)arg;
    PyObject *names = PyList_New(0);
    if (names == NULL) return NULL;
#define ADD(slot, function)                                       \
    if (type->slot == function) {                                 \
        PyObject *name = PyUnicode_FromString(#slot);             \
        if (name == NULL || PyList_Append(names, name) < 0) {     \
            Py_XDECREF(name);                                     \
            Py_DECREF(names);                                     \
            return NULL;                                          \
        }                                                         \
        Py_DECREF(name);                                          \
    }
    ADD(tp_dealloc, hooks_dealloc)
    ADD(tp_alloc, hooks_alloc)
    ADD(tp_free, hooks_free)
    ADD(tp_init, hooks_init)
    ADD(tp_getattro, hooks_getattro)
    ADD(tp_setattro, hooks_setattro)
#undef ADD
    return names;
}

static PyMethodDef functions[] = {
    {"from_argument", from_argument, METH_O, NULL},
    {"from_slot", from_slot, METH_O, NULL},
    {"from_base_slot", from_base_slot, METH_O, NULL},
    {"from_argument_and_slot", from_argument_and_slot, METH_VARARGS, NULL},
    {"from_unknown_slot", from_unknown_slot, METH_O, NULL},
    {"describe", describe, METH_O, NULL},
    {"plain_slots", plain_slots, METH_O, NULL},
    {"hooks_slots", hooks_slots, METH_O, NULL},
    {"ready_broken", ready_broken, METH_NOARGS, NULL},
    {"ready_broken_child", ready_broken_child, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static int exec_module(PyObject *module)
{
    if (PyType_Ready(&SizedType) < 0) return -1;
    if (PyType_Ready(&OtherSizedType) < 0) return -1;
    if (PyType_Ready(&PlainType) < 0) return -1;
    BothType.tp_bases = PyTuple_Pack(2, &SizedType, &PlainType);
    if (BothType.tp_bases == NULL) return -1;
    if (PyType_Ready(&BothType) < 0) return -1;
    if (PyType_Ready(&HooksType) < 0) return -1;
    SizedHooksType.tp_bases = PyTuple_Pack(2, &SizedType, &HooksType);
    if (SizedHooksType.tp_bases == NULL) return -1;
    if (PyType_Ready(&SizedHooksType) < 0) return -1;
    if (PyType_Ready(&FinalType) < 0) return -1;
    BrokenType.tp_bases = PyTuple_Pack(2, &SizedType, &SizedType);
    if (BrokenType.tp_bases == NULL) return -1;
    if (PyModule_AddObjectRef(module, "Sized", (PyObject *)&SizedType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "OtherSized", (PyObject *)&OtherSizedType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Plain", (PyObject *)&PlainType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Both", (PyObject *)&BothType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Hooks", (PyObject *)&HooksType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "SizedHooks", (PyObject *)&SizedHooksType) < 0) return -1;
    if (PyModule_AddObjectRef(module, "Final", (PyObject *)&FinalType) < 0) return -1;
    return 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, exec_module},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    .m_name = "cpyext_multiple_bases",
    .m_methods = functions,
    .m_slots = module_slots,
};

PyMODINIT_FUNC PyInit_cpyext_multiple_bases(void)
{
    return PyModuleDef_Init(&moduledef);
}
