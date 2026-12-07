//! Ownerless `virtualizable!` ARRAY identity includes the length offset
//! (`descr.py get_field_arraylen_descr` keys on the enclosing ARRAY).

const TOKEN_OFFSET: usize = 0;

mod len_at_zero {
    use super::TOKEN_OFFSET;

    pub struct State;

    majit_macros::virtualizable! {
        state = State,
        name = "len_at_zero",
        heap_ptr = |_s: &State| std::ptr::null_mut::<u8>(),
        token_offset = TOKEN_OFFSET,
        arrays = {
            items: int @ (0) {
                length_offset: 0usize,
                items_offset: 8usize,
            },
        },
    }
}

mod len_at_sixteen {
    use super::TOKEN_OFFSET;

    pub struct State;

    majit_macros::virtualizable! {
        state = State,
        name = "len_at_sixteen",
        heap_ptr = |_s: &State| std::ptr::null_mut::<u8>(),
        token_offset = TOKEN_OFFSET,
        arrays = {
            items: int @ (0) {
                length_offset: 16usize,
                items_offset: 8usize,
            },
        },
    }
}

#[test]
fn ownerless_declarations_that_differ_only_in_length_offset_give_two_descrs() {
    let a = len_at_zero::build_virtualizable_info();
    let b = len_at_sixteen::build_virtualizable_info();
    assert_eq!(a.array_descrs.len(), 1);
    assert_eq!(b.array_descrs.len(), 1);
    assert!(
        !std::sync::Arc::ptr_eq(&a.array_descrs[0], &b.array_descrs[0]),
        "vable::GcArray<item>@items,len@length must keep length offsets apart"
    );
}
