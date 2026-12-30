/* A type whose instances this runtime's allocator never handed out.

   `_cffi_backend.c allocate_owning_object` says it plainly: "objects with
   &CDataOwning_Type are always allocated with either a plain malloc() or
   calloc(), and freed with free()".  A block like that is unknown to whatever
   census the object allocator keeps, and the deallocator's `free` leaves that
   census unchanged -- so nothing may be read out of the block once the
   deallocator has returned.

   Instances come from a pool here rather than `malloc` so that the words a
   released block held are still there to be read: the deallocator fills its
   slot with a pattern, and a write that reaches the block afterwards shows up
   as a byte that is no longer the pattern. */

#include <Python.h>
#include <string.h>

#define SLOT_BYTES 128
#define SLOTS 8
#define PATTERN 0xA5

typedef struct {
    PyObject_HEAD
    long tag;
} Foreign;

typedef union {
    Foreign object;
    char bytes[SLOT_BYTES];
    double alignment;
} Slot;

static Slot pool[SLOTS];
static int taken;
static char *released;

static void foreign_dealloc(PyObject *self)
{
    released = (char *)self;
    memset(released, PATTERN, SLOT_BYTES);
}

static PyTypeObject ForeignType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_foreign_block.Foreign",
    .tp_basicsize = sizeof(Foreign),
    .tp_dealloc = foreign_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

/* One instance, built on a block of this module's own and let go of again.

   `fill` is what the slot holds when `PyObject_Init` is handed it: zero is
   what `calloc` leaves, and anything else is what `malloc` leaves --
   `_cffi_backend.c allocate_owning_object` uses whichever the allocator it
   was given asks for, and its `should_clear_after_alloc=False` case is the
   second. */
static PyObject *make(PyObject *self, PyObject *arg)
{
    Slot *slot;
    long fill;

    (void)self;
    fill = PyLong_AsLong(arg);
    if (fill == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (taken >= SLOTS) {
        PyErr_SetString(PyExc_RuntimeError, "the pool is spent");
        return NULL;
    }
    slot = &pool[taken++];
    memset(slot, (int)(unsigned char)fill, sizeof(*slot));
    if (PyObject_Init((PyObject *)slot, &ForeignType) == NULL) {
        return NULL;
    }
    slot->object.tag = 1234;
    Py_DECREF((PyObject *)slot);
    Py_RETURN_NONE;
}

/* Whether the block the deallocator gave back still reads as it left it. */
static PyObject *released_intact(PyObject *self, PyObject *noargs)
{
    size_t i;

    (void)self;
    (void)noargs;
    if (released == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "no block has been released");
        return NULL;
    }
    for (i = 0; i < SLOT_BYTES; i++) {
        if ((unsigned char)released[i] != PATTERN) {
            return PyLong_FromSsize_t((Py_ssize_t)i);
        }
    }
    return PyLong_FromSsize_t(-1);
}

static PyObject *released_yet(PyObject *self, PyObject *noargs)
{
    (void)self;
    (void)noargs;
    return PyBool_FromLong(released != NULL);
}

/* A type that keeps the blocks of its dead instances and builds the next ones
   on them, as Cython's `@freelist` does.  The block is the object allocator's,
   and stays the type's until `tp_free` is called on it. */

#define KEPT 8

typedef struct {
    PyObject_HEAD
    long tag;
    long rest[8];
} Kept;

static Kept *kept[KEPT];
static int kept_count;
static long reused;

static PyObject *kept_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    Kept *self;

    (void)args;
    (void)kwds;
    if (kept_count > 0 && type->tp_basicsize == sizeof(Kept)) {
        /* The header is left as the last instance had it: `PyObject_INIT` is
           what a block has to go through, and not `memset`. */
        self = kept[--kept_count];
        if (PyObject_INIT(self, type) == NULL) {
            return NULL;
        }
        reused++;
    } else {
        self = (Kept *)type->tp_alloc(type, 0);
        if (self == NULL) {
            return NULL;
        }
    }
    self->tag = 4321;
    return (PyObject *)self;
}

static void kept_dealloc(PyObject *self)
{
    PyTypeObject *type = Py_TYPE(self);

    if (kept_count < KEPT && type->tp_basicsize == sizeof(Kept)) {
        kept[kept_count++] = (Kept *)self;
    } else {
        type->tp_free(self);
    }
}

static void kept_heap_dealloc(PyObject *self)
{
    PyTypeObject *type = Py_TYPE(self);

    kept_dealloc(self);
    Py_DECREF(type);
}

static PyObject *kept_tag(PyObject *self, PyObject *noargs)
{
    (void)noargs;
    return PyLong_FromLong(((Kept *)self)->tag);
}

static PyMethodDef kept_methods[] = {
    {"tag", kept_tag, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject KeptType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cpyext_foreign_block.Kept",
    .tp_basicsize = sizeof(Kept),
    .tp_new = kept_new,
    .tp_dealloc = kept_dealloc,
    .tp_methods = kept_methods,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
};

static PyType_Slot kept_heap_slots[] = {
    {Py_tp_new, kept_new},
    {Py_tp_dealloc, kept_heap_dealloc},
    {Py_tp_methods, kept_methods},
    {0, NULL},
};

static PyType_Spec kept_heap_spec = {
    .name = "cpyext_foreign_block.KeptHeap",
    .basicsize = sizeof(Kept),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = kept_heap_slots,
};

/* How many blocks the allocator hands out while the type still has them. */
static PyObject *kept_handed_out(PyObject *self, PyObject *noargs)
{
    enum { TRIES = 4000 };
    static void *blocks[TRIES];
    long hits = 0;
    int i, j;

    (void)self;
    (void)noargs;
    for (i = 0; i < TRIES; i++) {
        blocks[i] = PyObject_Malloc(sizeof(Kept));
        for (j = 0; j < kept_count; j++) {
            hits += blocks[i] == (void *)kept[j];
        }
    }
    for (i = 0; i < TRIES; i++) {
        PyObject_Free(blocks[i]);
    }
    return PyLong_FromLong(hits);
}

/* (blocks kept now, instances built on a kept block so far) */
static PyObject *kept_state(PyObject *self, PyObject *noargs)
{
    (void)self;
    (void)noargs;
    return Py_BuildValue("(il)", kept_count, reused);
}

static PyMethodDef methods[] = {
    {"kept_handed_out", kept_handed_out, METH_NOARGS, NULL},
    {"kept_state", kept_state, METH_NOARGS, NULL},
    {"make", make, METH_O, NULL},
    {"released_intact", released_intact, METH_NOARGS, NULL},
    {"released_yet", released_yet, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "cpyext_foreign_block", NULL, -1, methods,
};

PyMODINIT_FUNC PyInit_cpyext_foreign_block(void)
{
    PyObject *created, *heap;

    if (PyType_Ready(&ForeignType) < 0 || PyType_Ready(&KeptType) < 0) {
        return NULL;
    }
    created = PyModule_Create(&module);
    if (created == NULL) {
        return NULL;
    }
    heap = PyType_FromSpec(&kept_heap_spec);
    if (heap == NULL || PyModule_AddObjectRef(created, "KeptHeap", heap) < 0 ||
        PyModule_AddObjectRef(created, "Kept", (PyObject *)&KeptType) < 0) {
        Py_XDECREF(heap);
        Py_DECREF(created);
        return NULL;
    }
    Py_DECREF(heap);
    return created;
}
