/* A heap type's block is a PyHeapTypeObject: C reads ht_name, ht_qualname,
   ht_module, ht_token, the suites, and the members that follow the metaclass. */
#include <Python.h>
#include <structmember.h>
#include <string.h>

#ifndef PyHeapType_GET_MEMBERS
#define PyHeapType_GET_MEMBERS(etype) \
    ((PyMemberDef *)(((char *)etype) + Py_TYPE(etype)->tp_basicsize))
#endif

typedef struct {
    PyObject_HEAD
    long first;
    long second;
} PlainObject;

static PyMemberDef plain_members[] = {
    {"first", Py_T_LONG, offsetof(PlainObject, first), 0, NULL},
    {"second", Py_T_LONG, offsetof(PlainObject, second), 0, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot plain_slots[] = {
    {Py_tp_members, (void *)plain_members},
    {Py_tp_token, Py_TP_USE_SPEC},
    {0, NULL},
};

static PyType_Spec plain_spec = {
    "cpyext_heap_type.inner.Plain",
    sizeof(PlainObject),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    plain_slots,
};

struct meta_data {
    long tag;
    long pad[7];
};

static PyType_Slot meta_slots[] = {
    {Py_tp_base, NULL},
    {0, NULL},
};

static PyType_Spec meta_spec = {
    "cpyext_heap_type.Meta",
    -(int)sizeof(struct meta_data),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    meta_slots,
};

typedef struct {
    PyObject_HEAD
    long value;
} OneObject;

static PyMemberDef one_members[] = {
    {"value", Py_T_LONG, offsetof(OneObject, value), 0, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot one_slots[] = {
    {Py_tp_members, (void *)one_members},
    {0, NULL},
};

static PyType_Spec one_spec = {
    "cpyext_heap_type.One",
    sizeof(OneObject),
    0,
    Py_TPFLAGS_DEFAULT,
    one_slots,
};

typedef struct {
    PyObject_HEAD
    long value;
} TwoObject;

static PyMemberDef two_members[] = {
    {"value", Py_T_LONG, offsetof(TwoObject, value), 0, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot two_slots[] = {
    {Py_tp_members, (void *)two_members},
    {0, NULL},
};

static PyType_Spec two_spec = {
    "cpyext_heap_type.Two",
    sizeof(TwoObject),
    0,
    Py_TPFLAGS_DEFAULT,
    two_slots,
};

static PyObject *Meta;

static PyMemberDef bad_neg_members[] = {
    {"x", Py_T_LONG, -1, Py_RELATIVE_OFFSET, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot bad_neg_slots[] = {
    {Py_tp_members, (void *)bad_neg_members},
    {0, NULL},
};

static PyType_Spec bad_neg_spec = {
    "cpyext_heap_type.Bad",
    -8,
    0,
    Py_TPFLAGS_DEFAULT,
    bad_neg_slots,
};

static PyMemberDef bad_unextended_members[] = {
    {"x", Py_T_LONG, 0, Py_RELATIVE_OFFSET, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot bad_unextended_slots[] = {
    {Py_tp_members, (void *)bad_unextended_members},
    {0, NULL},
};

static PyType_Spec bad_unextended_spec = {
    "cpyext_heap_type.Bad",
    sizeof(PyObject),
    0,
    Py_TPFLAGS_DEFAULT,
    bad_unextended_slots,
};

static PyMemberDef bad_range_members[] = {
    {"x", Py_T_LONG, 8, Py_RELATIVE_OFFSET, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot bad_range_slots[] = {
    {Py_tp_members, (void *)bad_range_members},
    {0, NULL},
};

static PyType_Spec bad_range_spec = {
    "cpyext_heap_type.Bad",
    -8,
    0,
    Py_TPFLAGS_DEFAULT,
    bad_range_slots,
};

static PyType_Spec nameless_spec = {
    NULL,
    sizeof(PyObject),
    0,
    Py_TPFLAGS_DEFAULT,
    NULL,
};

static PyMemberDef two_rows[] = {
    {"a", Py_T_LONG, offsetof(TwoObject, value), 0, NULL},
    {"b", Py_T_LONG, offsetof(TwoObject, value), 0, NULL},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot repeated_members_slots[] = {
    {Py_tp_members, (void *)two_members},
    {Py_tp_members, (void *)two_rows},
    {0, NULL},
};

static PyType_Slot repeated_doc_slots[] = {
    {Py_tp_doc, (void *)"one"},
    {Py_tp_doc, (void *)"two"},
    {0, NULL},
};

static PyType_Slot null_members_slots[] = {
    {Py_tp_members, NULL},
    {0, NULL},
};

static PyObject *bad_slots(PyType_Slot *slots)
{
    PyType_Spec spec = {
        "cpyext_heap_type.Bad",
        sizeof(TwoObject),
        0,
        Py_TPFLAGS_DEFAULT,
        slots,
    };
    return PyType_FromSpec(&spec);
}

static PyObject *heap_names(PyObject *self, PyObject *type)
{
    PyHeapTypeObject *heap = (PyHeapTypeObject *)type;
    (void)self;
    return Py_BuildValue("(OOO)",
                         heap->ht_name ? heap->ht_name : Py_None,
                         heap->ht_qualname ? heap->ht_qualname : Py_None,
                         heap->ht_module ? heap->ht_module : Py_None);
}

static PyObject *suites_are_own(PyObject *self, PyObject *type)
{
    PyHeapTypeObject *heap = (PyHeapTypeObject *)type;
    PyTypeObject *tp = (PyTypeObject *)type;
    (void)self;
    return PyBool_FromLong(
        tp->tp_as_async == &heap->as_async
        && tp->tp_as_number == &heap->as_number
        && tp->tp_as_sequence == &heap->as_sequence
        && tp->tp_as_mapping == &heap->as_mapping
        && tp->tp_as_buffer == &heap->as_buffer);
}

static PyObject *members_are_own(PyObject *self, PyObject *type)
{
    PyTypeObject *tp = (PyTypeObject *)type;
    (void)self;
    return PyBool_FromLong(
        tp->tp_members == PyHeapType_GET_MEMBERS((PyHeapTypeObject *)type));
}

static PyObject *token_is_spec(PyObject *self, PyObject *type)
{
    PyHeapTypeObject *heap = (PyHeapTypeObject *)type;
    (void)self;
    return PyBool_FromLong(heap->ht_token == (void *)&plain_spec);
}

static PyObject *meta_tag(PyObject *self, PyObject *type)
{
    struct meta_data *data;
    (void)self;
    data = PyObject_GetTypeData(type, (PyTypeObject *)Meta);
    if (data == NULL) {
        return NULL;
    }
    return PyLong_FromLong(data->tag);
}

static PyObject *bad_members(PyObject *self, PyObject *kind)
{
    long which = PyLong_AsLong(kind);
    (void)self;
    if (which == -1 && PyErr_Occurred()) {
        return NULL;
    }
    switch (which) {
    case 0:
        return PyType_FromSpec(&bad_neg_spec);
    case 1:
        return PyType_FromSpec(&bad_unextended_spec);
    case 2:
        return PyType_FromSpec(&bad_range_spec);
    case 3:
        return PyType_FromSpec(&nameless_spec);
    case 4:
        return bad_slots(repeated_members_slots);
    case 5:
        return bad_slots(repeated_doc_slots);
    case 6:
        return bad_slots(null_members_slots);
    default:
        PyErr_SetString(PyExc_ValueError, "unknown kind");
        return NULL;
    }
}

static int stamp_meta(PyObject *type, long tag)
{
    struct meta_data *data = PyObject_GetTypeData(type, (PyTypeObject *)Meta);
    int i;
    if (data == NULL) {
        return -1;
    }
    data->tag = tag;
    for (i = 0; i < 7; i++) {
        data->pad[i] = 7;
    }
    return 0;
}

/* Gives the metaclass's fields of a class a value. */
static PyObject *set_meta_tag(PyObject *self, PyObject *args)
{
    PyObject *type;
    long tag;
    (void)self;
    if (!PyArg_ParseTuple(args, "Ol", &type, &tag) || stamp_meta(type, tag) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

/* A type from a spec whose name and docstring are gone when it returns, with
   what the type says they are. */
static PyObject *temporary(PyObject *self, PyObject *unused)
{
    char name[] = "cpyext_heap_type.Temporary";
    char doc[] = "gone after the call";
    PyType_Slot slots[] = {{Py_tp_doc, doc}, {0, NULL}};
    PyType_Spec spec = {name, sizeof(PyObject), 0, Py_TPFLAGS_DEFAULT, slots};
    PyTypeObject *type = (PyTypeObject *)PyType_FromSpec(&spec);
    (void)self;
    (void)unused;
    if (type == NULL) {
        return NULL;
    }
    memset(name, 'x', sizeof(name) - 1);
    memset(doc, 'x', sizeof(doc) - 1);
    return Py_BuildValue("(Nss)", type, type->tp_name, type->tp_doc);
}

static int add_type(PyObject *module, const char *name, PyObject *type)
{
    if (type == NULL) {
        return -1;
    }
    if (PyModule_AddObjectRef(module, name, type) < 0) {
        Py_DECREF(type);
        return -1;
    }
    Py_DECREF(type);
    return 0;
}

static PyMethodDef methods[] = {
    {"heap_names", heap_names, METH_O, NULL},
    {"suites_are_own", suites_are_own, METH_O, NULL},
    {"members_are_own", members_are_own, METH_O, NULL},
    {"token_is_spec", token_is_spec, METH_O, NULL},
    {"meta_tag", meta_tag, METH_O, NULL},
    {"bad_members", bad_members, METH_O, NULL},
    {"set_meta_tag", set_meta_tag, METH_VARARGS, NULL},
    {"temporary", temporary, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static int heap_type_exec(PyObject *module)
{
    PyObject *plain;
    PyObject *one;
    PyObject *two;

    meta_slots[0].pfunc = (void *)&PyType_Type;

    plain = PyType_FromModuleAndSpec(module, &plain_spec, NULL);
    if (add_type(module, "Plain", plain) < 0) {
        return -1;
    }

    Meta = PyType_FromSpec(&meta_spec);
    if (add_type(module, "Meta", Meta) < 0) {
        Meta = NULL;
        return -1;
    }
    Py_INCREF(Meta);

    one = PyType_FromMetaclass((PyTypeObject *)Meta, module, &one_spec, NULL);
    if (one == NULL) {
        return -1;
    }
    if (stamp_meta(one, 11) < 0) {
        Py_DECREF(one);
        return -1;
    }
    if (add_type(module, "One", one) < 0) {
        return -1;
    }

    two = PyType_FromMetaclass((PyTypeObject *)Meta, module, &two_spec, NULL);
    if (two == NULL) {
        return -1;
    }
    if (stamp_meta(two, 22) < 0) {
        Py_DECREF(two);
        return -1;
    }
    if (add_type(module, "Two", two) < 0) {
        return -1;
    }
    return 0;
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void *)heap_type_exec},
    {0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "cpyext_heap_type",
    "pyre cpyext heap type module",
    0,
    methods,
    slots,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC
PyInit_cpyext_heap_type(void)
{
    return PyModuleDef_Init(&moduledef);
}
