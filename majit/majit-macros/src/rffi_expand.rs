//! Expansion of `llexternal`, `register_external`, `cextern_variable`,
//! `copaque_ptr`, `llexternal_use_eci`, and `external_compilation_info`.
//!
//! `llexternal` (`rffi.py`) builds the funcptr, then `call_external_function`,
//! then the forwarding wrapper. The derivations below follow that function's
//! order: `calling_conv`, callback scan, `releasegil` → `invoke_around_handlers`,
//! `random_effects_on_gcobjs`, then `assert not (elidable_function and
//! random_effects_on_gcobjs)`.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Expr, Ident, LitBool, LitInt, LitStr, Meta, Path, Token, Type, Visibility,
    bracketed, parse::Parse, parse::ParseStream,
};

pub fn expand_llexternal(input: TokenStream) -> syn::Result<TokenStream> {
    let parsed: LlexternalInput = syn::parse2(input)?;
    Ok(parsed.expand())
}

pub fn expand_register_external(input: TokenStream) -> syn::Result<TokenStream> {
    let parsed: RegisterExternalInput = syn::parse2(input)?;
    Ok(parsed.expand())
}

pub fn expand_copaque_ptr(input: TokenStream) -> syn::Result<TokenStream> {
    let head: majit_eci::parse::COpaquePtrHead = syn::parse2(input)?;
    let attrs = &head.attrs;
    let vis = &head.vis;
    let name = &head.name;
    let to_name = format_ident!("{}_TO", name);
    let marker_ident = format_ident!("_alloc_flavor_{}_TO", name);
    let c_name = &head.c_name;
    let doc = format!("c_name: {c_name}");
    let include_rel = format!("/majit_copaque/{}.rs", head.size_key());
    Ok(quote! {
        #(#attrs)*
        #[doc = #doc]
        #[repr(C)]
        #[allow(non_camel_case_types)]
        #vis struct #to_name {
            _opaque: [u8; 0],
        }
        #(#attrs)*
        /// `rffi.COpaque` is `lltype.OpaqueType` with `hints['external'] = 'C'`: raw, non-GC storage
        /// (`rclass.py getgcflavor` reads `_alloc_flavor_`).
        #[doc(hidden)]
        #[allow(non_upper_case_globals)]
        #vis const #marker_ident: &str = "raw";
        #(#attrs)*
        impl ::majit_rlib::rffi::COpaque for #to_name {
            const C_NAME: &'static str = #c_name;
            const GETSIZE: usize = include!(concat!(env!("OUT_DIR"), #include_rel));
        }
        #(#attrs)*
        #[allow(non_camel_case_types)]
        #vis type #name = *mut #to_name;
        #(#attrs)*
        #[cfg(not(majit_eci_build))]
        compile_error!("`copaque_ptr!` needs `majit_eci::build::compile_crate_ecis` in this crate's build.rs");
    })
}

/// `rffi.llexternal_use_eci`: the `PYPY_NO_OP` dummy. `compile_crate_ecis`
/// collects this macro and resolves `compilation_info` to an
/// `external_compilation_info!` const, so that ECI is in the compiled set.
pub fn expand_llexternal_use_eci(input: TokenStream) -> syn::Result<TokenStream> {
    let head: majit_eci::parse::LlexternalUseEciHead = syn::parse2(input)?;
    let attrs = &head.attrs;
    let vis = &head.vis;
    let name = &head.name;
    let eci = &head.compilation_info;
    let eci_doc = quote!(#eci).to_string().replace(" :: ", "::");
    let doc = format!("`rffi.llexternal_use_eci({eci_doc})`: the `PYPY_NO_OP` dummy.");
    Ok(quote! {
        #(#attrs)*
        #[inline(always)]
        #[doc = #doc]
        #vis fn #name() {
            let _: &::majit_rlib::rffi::ExternalCompilationInfo = &#eci;
        }
    })
}

pub fn expand_cextern_variable(input: TokenStream) -> syn::Result<TokenStream> {
    let head: majit_eci::parse::CExternVariableHead = syn::parse2(input)?;
    let attrs = &head.attrs;
    let getter_vis = &head.getter.0;
    let getter = &head.getter.1;
    let getter_c = format!("get_{}", head.name);
    let ty = &head.ty;
    let eci = &head.compilation_info;
    let sandboxsafe = head
        .sandboxsafe
        .as_ref()
        .map(|expr| quote! { , sandboxsafe = #expr });
    let nowrapper = head
        .nowrapper
        .as_ref()
        .map(|expr| quote! { , _nowrapper = #expr });
    let getter_item = quote! {
        #(#attrs)*
        ::majit_rlib::rffi::llexternal!(
            #getter_vis #getter = #getter_c,
            [],
            #ty,
            compilation_info = #eci
            #sandboxsafe
            #nowrapper
        );
    };
    if head.getter_only {
        return Ok(getter_item);
    }
    let (setter_vis, setter) = head.setter.as_ref().ok_or_else(|| {
        syn::Error::new(
            getter.span(),
            "cextern_variable with two names needs a setter",
        )
    })?;
    let setter_c = format!("set_{}", head.name);
    let setter_item = quote! {
        #(#attrs)*
        ::majit_rlib::rffi::llexternal!(
            #setter_vis #setter = #setter_c,
            [#ty],
            (),
            compilation_info = #eci
            #sandboxsafe
            #nowrapper
        );
    };
    Ok(quote! {
        #getter_item
        #setter_item
    })
}

pub fn expand_external_compilation_info(input: TokenStream) -> syn::Result<TokenStream> {
    let parsed: majit_eci::parse::EciInput = syn::parse2(input)?;
    let eci = parsed.to_eci()?;
    let vis = &parsed.vis;
    let name = &parsed.name;
    let field_inits = majit_eci::_ATTRIBUTES.iter().map(|field| {
        let ident = Ident::new(field, Span::call_site());
        let values = eci_field(&eci, field);
        quote! { #ident: &[#(#values),*] }
    });
    let use_cpp = eci.use_cpp_linker;
    let mut links = TokenStream::new();
    for lib in &eci.libraries {
        links.extend(quote! {
            #[link(name = #lib)]
            unsafe extern "C" {}
        });
    }
    for framework in &eci.frameworks {
        links.extend(quote! {
            #[link(name = #framework, kind = "framework")]
            unsafe extern "C" {}
        });
    }
    let build_guard = if !eci.separate_module_sources.is_empty()
        || !eci.separate_module_files.is_empty()
    {
        quote! {
            #[cfg(not(majit_eci_build))]
            compile_error!("`external_compilation_info!` with C sources needs `majit_eci::build::compile_crate_ecis` in this crate's build.rs");
        }
    } else {
        quote! {}
    };
    Ok(quote! {
        #vis const #name: ::majit_rlib::rffi::ExternalCompilationInfo =
            ::majit_rlib::rffi::ExternalCompilationInfo {
                #(#field_inits,)*
                use_cpp_linker: #use_cpp,
            };
        #links
        #build_guard
    })
}

fn eci_field<'a>(eci: &'a majit_eci::ExternalCompilationInfo, field: &str) -> &'a [String] {
    match field {
        "pre_include_bits" => &eci.pre_include_bits,
        "includes" => &eci.includes,
        "include_dirs" => &eci.include_dirs,
        "post_include_bits" => &eci.post_include_bits,
        "libraries" => &eci.libraries,
        "library_dirs" => &eci.library_dirs,
        "separate_module_sources" => &eci.separate_module_sources,
        "separate_module_files" => &eci.separate_module_files,
        "compile_extra" => &eci.compile_extra,
        "link_extra" => &eci.link_extra,
        "frameworks" => &eci.frameworks,
        "link_files" => &eci.link_files,
        "testonly_libraries" => &eci.testonly_libraries,
        other => panic!("unknown ExternalCompilationInfo field `{other}`"),
    }
}

struct LlexternalInput {
    link_attrs: Vec<LinkAttr>,
    vis: Visibility,
    name: Ident,
    c_name: String,
    args: Vec<Type>,
    result: Type,
    sandboxsafe: bool,
    releasegil: Tri,
    nowrapper: bool,
    calling_conv: Option<String>,
    elidable: bool,
    macro_name: Option<String>,
    random_effects: Tri,
    save_err: Expr,
    natural_arity: i64,
    compilation_info: Option<Expr>,
}

/// `extfunc.py` `register_external`: path plus effect flags, no wrapper.
struct RegisterExternalInput {
    path: Path,
    elidable: bool,
    canraise_false: bool,
}

#[derive(Clone, Copy)]
enum Tri {
    Auto,
    Bool(bool),
}

struct LinkAttr {
    attr: Attribute,
    /// `None` is an unconditional `#[link_name]`. `Some` is the `cfg_attr` predicate.
    cfg_pred: Option<TokenStream>,
}

impl Parse for LlexternalInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut link_attrs = Vec::new();
        for attr in input.call(Attribute::parse_outer)? {
            link_attrs.push(parse_link_attr(attr)?);
        }
        let vis: Visibility = input.parse()?;
        let name: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let c_name: LitStr = input.parse()?;
        input.parse::<Token![,]>()?;
        let args_content;
        bracketed!(args_content in input);
        let args: Punctuated<Type, Token![,]> =
            args_content.parse_terminated(Type::parse, Token![,])?;
        input.parse::<Token![,]>()?;
        let result: Type = input.parse()?;

        let mut sandboxsafe = false;
        let mut releasegil = Tri::Auto;
        let mut nowrapper = false;
        let mut calling_conv = None;
        let mut elidable = false;
        let mut macro_name = None;
        let mut random_effects = Tri::Auto;
        let mut save_err = None;
        let mut natural_arity = -1i64;
        let mut compilation_info = None;

        while input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
            if input.is_empty() {
                break;
            }
            let key = Ident::parse_any(input)?;
            input.parse::<Token![=]>()?;
            match key.to_string().as_str() {
                "sandboxsafe" => sandboxsafe = input.parse::<LitBool>()?.value(),
                "releasegil" => releasegil = parse_tri(input, &key)?,
                "_nowrapper" => nowrapper = input.parse::<LitBool>()?.value(),
                "calling_conv" => {
                    calling_conv = Some(input.parse::<LitStr>()?.value());
                }
                "elidable_function" => elidable = input.parse::<LitBool>()?.value(),
                "macro" => {
                    if input.peek(LitBool) {
                        let lit: LitBool = input.parse()?;
                        if !lit.value() {
                            return Err(syn::Error::new(
                                lit.span(),
                                "`macro` is `true` or the C macro's name (`rffi.py llexternal`)",
                            ));
                        }
                        macro_name = Some(c_name.value());
                    } else if input.peek(LitStr) {
                        macro_name = Some(input.parse::<LitStr>()?.value());
                    } else {
                        let expr: Expr = input.parse()?;
                        return Err(syn::Error::new_spanned(
                            expr,
                            "`macro` is `true` or the C macro's name (`rffi.py llexternal`)",
                        ));
                    }
                }
                "random_effects_on_gcobjs" => random_effects = parse_tri(input, &key)?,
                "save_err" => save_err = Some(input.parse()?),
                "natural_arity" => natural_arity = parse_signed_int(input)?,
                "compilation_info" => compilation_info = Some(input.parse()?),
                "_callable" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`_callable` is the ll2ctypes stand-in; declare the C function (or `macro = true`)",
                    ));
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown llexternal kwarg `{other}`"),
                    ));
                }
            }
        }
        if !input.is_empty() {
            return Err(input.error("unexpected tokens after llexternal arguments"));
        }
        if let Some(conv) = &calling_conv
            && conv != "c"
            && conv != "unknown"
            && conv != "win"
        {
            return Err(syn::Error::new(
                Span::call_site(),
                "calling_conv must be \"c\", \"unknown\", or \"win\"",
            ));
        }
        if macro_name.is_some() && !link_attrs.is_empty() {
            return Err(syn::Error::new_spanned(
                &link_attrs[0].attr,
                "link_name attributes apply to the generated extern funcptr; remove them when `macro` names `pypy_macro_wrapper_<name>`",
            ));
        }
        Ok(LlexternalInput {
            link_attrs,
            vis,
            name,
            c_name: c_name.value(),
            args: args.into_iter().collect(),
            result,
            sandboxsafe,
            releasegil,
            nowrapper,
            calling_conv,
            elidable,
            macro_name,
            random_effects,
            save_err: save_err
                .unwrap_or_else(|| syn::parse_quote!(::majit_rlib::rffi::RFFI_ERR_NONE)),
            natural_arity,
            compilation_info,
        })
    }
}

fn parse_link_attr(attr: Attribute) -> syn::Result<LinkAttr> {
    if attr.path().is_ident("link_name") {
        match &attr.meta {
            Meta::NameValue(name_value) => {
                require_link_name_str(&name_value.value)?;
                return Ok(LinkAttr {
                    attr,
                    cfg_pred: None,
                });
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    &attr,
                    "llexternal accepts `#[link_name = \"...\"]`, not another `link_name` form",
                ));
            }
        }
    }
    if attr.path().is_ident("cfg_attr") {
        let Meta::List(list) = &attr.meta else {
            return Err(syn::Error::new_spanned(
                &attr,
                "llexternal accepts `#[cfg_attr(<pred>, link_name = \"...\")]`",
            ));
        };
        let nested: Punctuated<Meta, Token![,]> =
            list.parse_args_with(Punctuated::parse_terminated)?;
        let mut metas = nested.into_iter();
        let Some(pred) = metas.next() else {
            return Err(syn::Error::new_spanned(
                &attr,
                "llexternal `#[cfg_attr]` needs a predicate and `link_name = \"...\"`",
            ));
        };
        let mut saw_link_name = false;
        for meta in metas {
            match &meta {
                Meta::NameValue(name_value) if name_value.path.is_ident("link_name") => {
                    require_link_name_str(&name_value.value)?;
                    saw_link_name = true;
                }
                _ => {
                    return Err(syn::Error::new_spanned(
                        meta,
                        "llexternal `#[cfg_attr]` may only set `link_name = \"...\"`",
                    ));
                }
            }
        }
        if !saw_link_name {
            return Err(syn::Error::new_spanned(
                &attr,
                "llexternal `#[cfg_attr]` needs `link_name = \"...\"`",
            ));
        }
        return Ok(LinkAttr {
            attr,
            cfg_pred: Some(quote! { #pred }),
        });
    }
    Err(syn::Error::new_spanned(
        attr,
        "llexternal accepts only `#[link_name = \"...\"]` and `#[cfg_attr(<pred>, link_name = \"...\")]`",
    ))
}

fn require_link_name_str(expr: &Expr) -> syn::Result<()> {
    match expr {
        Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Str(_)) => Ok(()),
        _ => Err(syn::Error::new_spanned(
            expr,
            "link_name value must be a string literal",
        )),
    }
}

fn parse_tri(input: ParseStream, key: &Ident) -> syn::Result<Tri> {
    if input.peek(LitBool) {
        return Ok(Tri::Bool(input.parse::<LitBool>()?.value()));
    }
    let ident: Ident = input.parse()?;
    if ident == "auto" {
        Ok(Tri::Auto)
    } else {
        Err(syn::Error::new(
            ident.span(),
            format!("`{key}` is `auto`, `true`, or `false`"),
        ))
    }
}

fn parse_signed_int(input: ParseStream) -> syn::Result<i64> {
    let neg = if input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        true
    } else {
        false
    };
    let lit: LitInt = input.parse()?;
    let value = lit.base10_parse::<i64>()?;
    Ok(if neg { -value } else { value })
}

fn cfg_gate(pred: &TokenStream, items: TokenStream) -> TokenStream {
    if items.is_empty() {
        return items;
    }
    let file: syn::File = match syn::parse2(items) {
        Ok(file) => file,
        Err(err) => return err.to_compile_error(),
    };
    let mut out = TokenStream::new();
    for item in file.items {
        out.extend(quote! {
            #[cfg(#pred)]
            #item
        });
    }
    out
}

fn type_is_fn(ty: &Type) -> bool {
    type_bare_fn(ty).is_some()
}

fn type_bare_fn(ty: &Type) -> Option<&syn::TypeBareFn> {
    match ty {
        Type::BareFn(bare) => Some(bare),
        Type::Paren(paren) => type_bare_fn(&paren.elem),
        Type::Group(group) => type_bare_fn(&group.elem),
        _ => None,
    }
}

/// `rffi.py` `RFFI_*` integer values. A path whose last segment is one of
/// these names resolves to that integer; the emitted `assert!(lit == expr)`
/// fails the build if the const drifts from this table.
fn rffi_flag(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Int(int) => int.base10_parse().ok(),
            _ => None,
        },
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(_)) => {
            rffi_flag(&unary.expr).map(|v| -v)
        }
        Expr::Binary(binary) if matches!(binary.op, syn::BinOp::BitOr(_)) => {
            Some(rffi_flag(&binary.left)? | rffi_flag(&binary.right)?)
        }
        Expr::Path(path) => {
            let name = path.path.segments.last()?.ident.to_string();
            Some(match name.as_str() {
                "RFFI_SAVE_ERRNO" => 1,
                "RFFI_READSAVED_ERRNO" => 2,
                "RFFI_ZERO_ERRNO_BEFORE" => 4,
                "RFFI_FULL_ERRNO" => 1 | 2,
                "RFFI_FULL_ERRNO_ZERO" => 1 | 4,
                "RFFI_SAVE_LASTERROR" => 8,
                "RFFI_READSAVED_LASTERROR" => 16,
                "RFFI_SAVE_WSALASTERROR" => 32,
                "RFFI_FULL_LASTERROR" => 8 | 16,
                "RFFI_ERR_NONE" => 0,
                "RFFI_ERR_ALL" => (1 | 2) | (8 | 16),
                "RFFI_ALT_ERRNO" => 64,
                _ => return None,
            })
        }
        Expr::Group(group) => rffi_flag(&group.expr),
        Expr::Paren(paren) => rffi_flag(&paren.expr),
        _ => None,
    }
}

/// `rffi.py` `llexternal` funcptr marker: a hidden `*const ()` const whose
/// initializer is the named function item.
fn funcptr_marker_const(vis: &Visibility, marker: Ident, leaf: TokenStream) -> TokenStream {
    quote! {
        #[doc(hidden)]
        #[allow(non_upper_case_globals)]
        #vis const #marker: *const () = #leaf as *const ();
    }
}

fn elidable_funcptr_marker_tokens(
    vis: &Visibility,
    name: &Ident,
    leaf: TokenStream,
) -> TokenStream {
    let marker = format_ident!("_callable_elidable_function_{}", name);
    funcptr_marker_const(vis, marker, leaf)
}

fn canraise_false_funcptr_marker_tokens(
    vis: &Visibility,
    name: &Ident,
    leaf: TokenStream,
) -> TokenStream {
    let marker = format_ident!("_funcptr_canraise_false_{}", name);
    funcptr_marker_const(vis, marker, leaf)
}

fn register_external_funcptr_marker_tokens(
    vis: &Visibility,
    name: &Ident,
    leaf: TokenStream,
) -> TokenStream {
    let marker = format_ident!("_register_external_function_{}", name);
    funcptr_marker_const(vis, marker, leaf)
}

impl Parse for RegisterExternalInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let path: Path = input.parse()?;
        for segment in &path.segments {
            if !matches!(segment.arguments, syn::PathArguments::None) {
                return Err(syn::Error::new_spanned(
                    &segment.arguments,
                    "register_external path cannot have generic arguments",
                ));
            }
        }
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
        let mut elidable = false;
        let mut canraise_false = false;
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "elidable" => {
                    if input.peek(Token![=]) {
                        return Err(syn::Error::new(
                            key.span(),
                            "register_external takes `elidable`, not `elidable = ...`",
                        ));
                    }
                    elidable = true;
                }
                "canraise" => {
                    input.parse::<Token![=]>()?;
                    let lit: LitBool = input.parse()?;
                    if lit.value() {
                        return Err(syn::Error::new(
                            lit.span(),
                            "register_external accepts `canraise = false` only",
                        ));
                    }
                    canraise_false = true;
                }
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown register_external flag `{key}`"),
                    ));
                }
            }
            if input.peek(Token![,]) {
                input.parse::<Token![,]>()?;
            } else if !input.is_empty() {
                return Err(input.error("expected `,` between register_external flags"));
            }
        }
        Ok(RegisterExternalInput {
            path,
            elidable,
            canraise_false,
        })
    }
}

impl RegisterExternalInput {
    fn expand(&self) -> TokenStream {
        let name_str = self
            .path
            .segments
            .iter()
            .map(|segment| segment.ident.to_string())
            .collect::<Vec<_>>()
            .join("__");
        let name = format_ident!("{}", name_str);
        let vis = Visibility::Inherited;
        let path = &self.path;
        let leaf = quote! { #path };
        let mut out = register_external_funcptr_marker_tokens(&vis, &name, leaf.clone());
        if self.elidable {
            out.extend(elidable_funcptr_marker_tokens(&vis, &name, leaf.clone()));
        }
        if self.canraise_false {
            out.extend(canraise_false_funcptr_marker_tokens(&vis, &name, leaf));
        }
        out
    }
}

impl LlexternalInput {
    fn expand(&self) -> TokenStream {
        if self.natural_arity < -1 || self.natural_arity > self.args.len() as i64 {
            return syn::Error::new(
                Span::call_site(),
                "natural_arity is -1, or the number of fixed parameters before `...`",
            )
            .to_compile_error();
        }
        if let Some(ty) = self.args.iter().find(|ty| {
            type_is_fn(ty) && type_bare_fn(ty).is_some_and(|bare| bare.unsafety.is_none())
        }) {
            return syn::Error::new_spanned(
                ty,
                "an llexternal callback parameter is a C function pointer: spell it `unsafe extern \"C\" fn(...)`",
            )
            .to_compile_error();
        }
        let has_callback = self.args.iter().any(type_is_fn);
        let invoke = match self.releasegil {
            Tri::Bool(value) => value,
            Tri::Auto => !self.sandboxsafe && !self.nowrapper,
        };
        // rffi.py llexternal: random_effects_on_gcobjs='auto' becomes
        // invoke_around_handlers or has_callback, decided here because every
        // input is a literal.
        let random_effects = match self.random_effects {
            Tri::Bool(value) => value,
            Tri::Auto => invoke || has_callback,
        };
        let save_err_value = rffi_flag(&self.save_err);
        let save_err_nonzero = save_err_value.unwrap_or(1) != 0;
        let register_funcptr = invoke && self.macro_name.is_none() && self.natural_arity == -1;

        let name = &self.name;
        let deriv = self.derivation_consts(has_callback, invoke, random_effects);
        let eci = self.compilation_info.as_ref().map(|eci| {
            // One module declares several externals (`fcntl_int`, `fcntl_str`,
            // …) that share an ECI. A fixed const name collides; the name is
            // the declaration's, the value is still that ECI.
            let info_name = format_ident!("_COMPILATION_INFO_{}", name);
            quote! {
                #[allow(non_upper_case_globals)]
                const #info_name: ::majit_rlib::rffi::ExternalCompilationInfo = #eci;
            }
        });

        let real = match self.expand_real(invoke, save_err_value, save_err_nonzero) {
            Ok(tokens) => {
                // The funcptr-valued marker names the graphless leaf the
                // real wrapper calls. The stub build has no C function behind
                // `__rffi_fp_*` (`expand_stub`), so this rides with
                // `expand_real`.
                let marker = self.random_effects_funcptr_marker(random_effects);
                let elidable_marker = self.elidable_funcptr_marker();
                let canraise_marker = self.canraise_funcptr_marker();
                quote! {
                    #tokens
                    #marker
                    #elidable_marker
                    #canraise_marker
                }
            }
            Err(tokens) => return tokens,
        };
        // `sandboxsafe = true` keeps one shape in every feature combination so
        // LLBC extracted under one feature set still matches the rustc body
        // (`rffi.py` `_safe_not_sandboxed`). `_nowrapper=True` returns the C
        // funcptr (`rffi.py` `llexternal`); a Rust stub body is Transparent in
        // LLBC and `CallControl.getcalldescr` then disagrees with the host_env
        // caller. Keep that opaque `extern` shape everywhere too.
        if self.sandboxsafe || self.nowrapper {
            return quote! {
                #deriv
                #eci
                #real
            };
        }
        let direct_funcptr =
            !invoke && !self.need_wrapper(save_err_nonzero) && self.natural_arity == -1;
        let stub = self.expand_stub(register_funcptr, direct_funcptr, invoke);
        let (stub_cfg, real_cfg) = self.variant_cfgs();
        let real = cfg_gate(&real_cfg, real);
        let stub = cfg_gate(&stub_cfg, stub);
        quote! {
            #deriv
            #eci
            #real
            #stub
        }
    }

    /// Non-sandboxsafe only. Stub under `any(not(feature = "host_env"),
    /// feature = "sandbox")`; real under `all(feature = "host_env",
    /// not(feature = "sandbox"))` (`rffi.py` `_safe_not_sandboxed`,
    /// `node.py` `db.sandbox`). Evaluated in the invoking crate.
    fn variant_cfgs(&self) -> (TokenStream, TokenStream) {
        (
            quote! { any(not(feature = "host_env"), feature = "sandbox") },
            quote! { all(feature = "host_env", not(feature = "sandbox")) },
        )
    }

    fn expand_real(
        &self,
        invoke: bool,
        save_err_value: Option<i64>,
        save_err_nonzero: bool,
    ) -> Result<TokenStream, TokenStream> {
        if self.nowrapper {
            let funcptr = self.funcptr_item(true);
            let save_err = &self.save_err;
            return Ok(quote! {
                const _: () = assert!(#save_err == ::majit_rlib::rffi::RFFI_ERR_NONE);
                #funcptr
            });
        }

        let name = &self.name;
        let funcptr = self.funcptr_item(false);
        let call_name = format_ident!("ccall_{}", name);
        let (params, arg_names) = self.params();
        let (wrapper_generics, wrapper_params, wrapper_conversions) =
            self.callback_wrapper_sig(invoke);
        let result = &self.result;
        let call_expr = self.call_expr(&arg_names);
        let save_err = &self.save_err;
        // `rffi.py llexternal` closes the wrapper over `save_err`, so its
        // graph reads a Constant, not a global.
        let (save_err_const, save_err_assert) = match save_err_value {
            Some(lit) => (
                quote! { #lit },
                quote! { const _: () = assert!(#lit == #save_err); },
            ),
            None => (quote! { #save_err }, quote! {}),
        };

        let around_attr = if invoke && self.macro_name.is_none() && self.natural_arity == -1 {
            let Some(lit) = save_err_value else {
                return Err(syn::Error::new_spanned(
                        &self.save_err,
                        "save_err must be an integer literal or an RFFI_* const so call_aroundstate_target can take an integer literal",
                    )
                    .to_compile_error());
            };
            let fp = self.funcptr_path();
            let abi = self.extern_abi();
            quote! { #[::majit_macros::call_aroundstate_target(funcptr = #fp, save_err = #lit, abi = #abi)] }
        } else {
            quote! {}
        };

        let body = if invoke {
            quote! {
                // `rgil.release` / `rgil.acquire`: `before_external_block` also leaves the STW RUNNING census.
                let __guard = ::majit_gc::gc_sync::before_external_block();
                if #save_err_const != 0 {
                    ::majit_rlib::rposix::_errno_before(#save_err_const);
                }
                let __res = unsafe { #call_expr };
                if #save_err_const != 0 {
                    ::majit_rlib::rposix::_errno_after(#save_err_const);
                }
                drop(__guard);
                __res
            }
        } else {
            quote! {
                if #save_err_const != 0 {
                    ::majit_rlib::rposix::_errno_before(#save_err_const);
                }
                let __res = unsafe { #call_expr };
                if #save_err_const != 0 {
                    ::majit_rlib::rposix::_errno_after(#save_err_const);
                }
                __res
            }
        };

        // The around-handler body is one shape on every target. The
        // non-around body depends on `calling_conv`: the default is `"c"`
        // except on windows when a wrapper exists, where `llexternal` uses
        // `"unknown"` and forces `need_wrapper`.
        let direct_on_c = !invoke && !self.macro_name.is_some() && !save_err_nonzero;
        let need_wrapper = !invoke && self.need_wrapper(save_err_nonzero);

        if invoke || need_wrapper {
            let header = if invoke {
                // `jit_close_stack` is innermost so it sees the function;
                // `call_aroundstate_target` then sees that function plus the
                // close-stack marker and adds its own sibling const.
                quote! {
                    #[inline(never)]
                    #around_attr
                    #[::majit_macros::jit_close_stack]
                }
            } else {
                quote! { #[::majit_macros::dont_look_inside] }
            };
            let vis = &self.vis;
            let funcptr_fnaddr = if invoke && self.macro_name.is_none() && self.natural_arity == -1
            {
                self.funcptr_fnaddr_registration()
            } else {
                quote! {}
            };
            // The residual callee is `ccall_<name>` (`call_external_function`).
            // `jit_trace_fnaddrs` must carry that path or the funcbox stays a
            // symbolic hash and the tracer cannot run the wrapper.
            //
            // Aroundstate (`invoke`, `rffi.py` `call_external_function` with
            // `_call_aroundstate_target_`): one HELPER_FNADDRS row, the
            // wrapper itself. Occupied merge and `desc.get()` agree on that
            // address (`ccall_c_tzset` / `ccall_c_dup`). The descr stub is
            // `CallDescr.create_call_stub` at `getcalldescr`, not a second
            // row for the same path.
            //
            // `releasegil=False` + `save_err` (`rposix.py` `c_getlogin`):
            // `#[dont_look_inside]` (`rffi.py` `need_wrapper` +
            // `jit.dont_look_inside`) registers the descr-word adapter under
            // the same `module_path!()::ccall_{name}` path. A second row of
            // the wrapper is a different address; merge last-wins one while
            // the occupied census compares every row.
            let ccall_fnaddr = if invoke || !self.ccall_dont_look_inside_emits_adapter() {
                self.ccall_fnaddr_registration()
            } else {
                quote! {}
            };
            let identity = crate::icf_identity_tokens(&call_name, &syn::Generics::default());
            Ok(quote! {
                #save_err_assert
                #funcptr
                #funcptr_fnaddr
                #ccall_fnaddr
                #header
                // `ccall_` + an upstream name with a leading `_` (`rposix._c_set_inheritable`) is `ccall__...`.
                #[allow(non_snake_case)]
                #vis unsafe fn #call_name(#(#params),*) -> #result {
                    #identity
                    #body
                }
                #vis unsafe fn #name #wrapper_generics (#(#wrapper_params),*) -> #result {
                    #wrapper_conversions
                    unsafe { #call_name(#(#arg_names),*) }
                }
            })
        } else if direct_on_c && self.calling_conv.is_none() {
            // unix: calling_conv "c" and no errno → call the funcptr.
            // windows: calling_conv "unknown" → wrapper (`need_wrapper`).
            // `dont_look_inside` is not applied under `cfg(windows)`: a proc-macro
            // attribute is expanded before cfg-elimination and would emit the
            // wrapper on every target.
            let vis = &self.vis;
            Ok(quote! {
                #funcptr
                #[cfg(not(windows))]
                #vis unsafe fn #name #wrapper_generics (#(#wrapper_params),*) -> #result {
                    #wrapper_conversions
                    unsafe { #call_expr }
                }
                #[cfg(windows)]
                #[inline(never)]
                #[allow(non_snake_case)]
                #vis unsafe fn #call_name(#(#params),*) -> #result {
                    unsafe { #call_expr }
                }
                #[cfg(windows)]
                #vis unsafe fn #name #wrapper_generics (#(#wrapper_params),*) -> #result {
                    #wrapper_conversions
                    unsafe { #call_name(#(#arg_names),*) }
                }
            })
        } else {
            let vis = &self.vis;
            Ok(quote! {
                #funcptr
                #vis unsafe fn #name #wrapper_generics (#(#wrapper_params),*) -> #result {
                    #wrapper_conversions
                    unsafe { #call_expr }
                }
            })
        }
    }

    /// `rffi.py` `llexternal` `need_wrapper` for a declaration without around
    /// handlers. When it is false the wrapper calls `__rffi_fp_<name>` itself.
    fn need_wrapper(&self, save_err_nonzero: bool) -> bool {
        let specified_not_c = self.calling_conv.as_deref().is_some_and(|c| c != "c");
        self.macro_name.is_some() || save_err_nonzero || specified_not_c
    }

    /// `rsandbox.py` `get_sandbox_stub`: rustc path panics; residual `ccall_`
    /// publishes and returns the zero of `R`. `fnname` is `fnobj._name`.
    /// `_nowrapper=True` real expansion is `extern <abi> { fn name }`; the stub
    /// uses that ABI so `CallControl.getcalldescr` sees one `FUNC.ARGS`.
    ///
    /// `direct_funcptr`: the real wrapper calls `__rffi_fp_<name>` with nothing
    /// in between, so a host-extracted graph has that funcptr as its residual
    /// callee, and no HELPER_FNADDRS row binds it. The generated fnaddr adapter
    /// then calls it by name, also in a stub build. `get_sandbox_stub` replaces
    /// the funcptr itself, so the name stays and reaches the publishing `ccall_`.
    fn expand_stub(
        &self,
        register_funcptr: bool,
        direct_funcptr: bool,
        invoke: bool,
    ) -> TokenStream {
        let vis = &self.vis;
        let name = &self.name;
        let call_name = format_ident!("ccall_{}", name);
        let (params, arg_names) = self.params();
        let (wrapper_generics, wrapper_params, _wrapper_conversions) =
            self.callback_wrapper_sig(invoke);
        let result = &self.result;
        let fnname = &self.c_name;
        let save_err = &self.save_err;
        let look_name = format_ident!("_jit_look_inside_{}", name);
        let look_call = format_ident!("_jit_look_inside_{}", call_name);
        let ccall_fnaddr = self.ccall_fnaddr_registration();
        let funcptr_fnaddr = if register_funcptr {
            self.funcptr_fnaddr_registration_targeting(&call_name)
        } else {
            quote! {}
        };
        let funcptr_stub = if direct_funcptr {
            let fp = self.funcptr_path();
            quote! {
                #[allow(dead_code)]
                unsafe fn #fp(#(#params),*) -> #result {
                    unsafe { #call_name(#(#arg_names),*) }
                }
            }
        } else {
            quote! {}
        };
        let abi = if self.nowrapper && self.macro_name.is_none() {
            let abi = self.extern_abi();
            quote! { extern #abi }
        } else {
            quote! {}
        };
        quote! {
            #[allow(unused_variables)]
            #vis unsafe #abi fn #name #wrapper_generics (#(#wrapper_params),*) -> #result {
                #[doc(hidden)]
                #[allow(non_upper_case_globals)]
                const #look_name: bool = false;
                let _ = #save_err;
                ::majit_rlib::rffi::sandbox_stub_panic(#fnname)
            }
            #[allow(unused_variables, non_snake_case)]
            #vis unsafe fn #call_name(#(#params),*) -> #result {
                #[doc(hidden)]
                #[allow(non_upper_case_globals)]
                const #look_call: bool = false;
                ::majit_rlib::rffi::sandbox_stub_publish(#fnname);
                unsafe { ::core::mem::zeroed() }
            }
            #funcptr_stub
            #ccall_fnaddr
            #funcptr_fnaddr
        }
    }

    fn derivation_consts(
        &self,
        has_callback: bool,
        invoke: bool,
        random_effects: bool,
    ) -> TokenStream {
        let name = &self.name;
        let sandbox = format_ident!("_SANDBOXSAFE_{}", name);
        let nowrap = format_ident!("_NOWRAPPER_{}", name);
        let conv = format_ident!("_CALLING_CONV_{}", name);
        let callback = format_ident!("_HAS_CALLBACK_{}", name);
        let around = format_ident!("_INVOKE_AROUND_HANDLERS_{}", name);
        let elidable = format_ident!("_ELIDABLE_FUNCTION_{}", name);
        let effects = format_ident!("_RANDOM_EFFECTS_ON_GCOBJS_{}", name);
        let sandbox_v = self.sandboxsafe;
        let nowrap_v = self.nowrapper;
        let elidable_v = self.elidable;
        let callback_v = has_callback;
        let conv_expr = if let Some(conv) = &self.calling_conv {
            quote! { #conv }
        } else if self.nowrapper {
            quote! { "c" }
        } else {
            quote! {
                {
                    #[cfg(windows)]
                    { "unknown" }
                    #[cfg(not(windows))]
                    { "c" }
                }
            }
        };
        let effects_marker = self.random_effects_presence_marker(random_effects, &effects);
        // `_nowrapper` returns the raw funcptr and converts no argument.
        let not_functype_asserts = if self.nowrapper {
            quote! {}
        } else {
            let asserts = self.args.iter().filter(|ty| !type_is_fn(ty)).map(|ty| {
                quote! {
                    const _: () = ::majit_rlib::rffi::_assert_not_functype::<#ty, _>();
                }
            });
            quote! { #(#asserts)* }
        };
        quote! {
            #[allow(non_upper_case_globals)]
            const #sandbox: bool = #sandbox_v;
            #[allow(non_upper_case_globals)]
            const #nowrap: bool = #nowrap_v;
            #[allow(non_upper_case_globals)]
            const #conv: &str = #conv_expr;
            #[allow(non_upper_case_globals)]
            const #callback: bool = #callback_v;
            #[allow(non_upper_case_globals)]
            const #around: bool = {
                let _ = #conv;
                #invoke
            };
            #[allow(non_upper_case_globals)]
            const #elidable: bool = #elidable_v;
            #effects_marker
            const _: () = assert!(!(#elidable && #effects));
            #not_functype_asserts
        }
    }

    /// `_RANDOM_EFFECTS_ON_GCOBJS_{name}` from the same bool that gates the
    /// funcptr marker. The marker itself is emitted with the real wrapper.
    fn random_effects_presence_marker(&self, random_effects: bool, effects: &Ident) -> TokenStream {
        quote! {
            #[allow(non_upper_case_globals)]
            const #effects: bool = #random_effects;
        }
    }

    /// Graphless leaf the wrapper calls: `__rffi_fp_{name}`, or `{name}` when
    /// `_nowrapper`. A `macro` llexternal is an ordinary extern funcptr whose
    /// link name is `pypy_macro_wrapper_<c_name>` (`rffi.py generate_macro_wrapper`).
    fn graphless_leaf(&self) -> TokenStream {
        if self.nowrapper {
            let name = &self.name;
            quote! { #name }
        } else {
            let fp = format_ident!("__rffi_fp_{}", self.name);
            quote! { #fp }
        }
    }

    /// `rffi.py llexternal` stores `random_effects_on_gcobjs` on the graphless
    /// C functionptr. Named after the llexternal `{name}`; the initializer is
    /// that leaf as a raw pointer so a variadic or `macro` funcptr typechecks.
    fn random_effects_funcptr_marker(&self, random_effects: bool) -> TokenStream {
        if !random_effects {
            return quote! {};
        }
        let marker = format_ident!("_random_effects_on_gcobjs_{}", self.name);
        funcptr_marker_const(&self.vis, marker, self.graphless_leaf())
    }

    /// `rffi.py llexternal` sets `_callable._elidable_function_` on the
    /// graphless C function; `call.py getcalldescr` reads it off the
    /// `direct_call`'s funcobj. Named after the llexternal `{name}`;
    /// the initializer is that leaf.
    fn elidable_funcptr_marker(&self) -> TokenStream {
        if !self.elidable {
            return quote! {};
        }
        elidable_funcptr_marker_tokens(&self.vis, &self.name, self.graphless_leaf())
    }

    /// `rffi.py llexternal` creates the C function with `canraise=False`;
    /// `canraise.py analyze_external_call` reads it off the funcobj. Named
    /// after the llexternal `{name}`; the initializer is that leaf.
    fn canraise_funcptr_marker(&self) -> TokenStream {
        canraise_false_funcptr_marker_tokens(&self.vis, &self.name, self.graphless_leaf())
    }

    fn params(&self) -> (Vec<TokenStream>, Vec<Ident>) {
        self.args
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                let ident = format_ident!("a{i}");
                (quote! { #ident: #ty }, ident)
            })
            .unzip()
    }

    /// Generics, parameters, and `_make_wrapper_for` conversions for the Rust
    /// wrapper `#name` (`rffi.py` `_isfunctype` / `_make_wrapper_for`).
    /// `ccall_<name>` and `__rffi_fp_<name>` keep the plain fn-pointer types.
    fn callback_wrapper_sig(&self, invoke: bool) -> (TokenStream, Vec<TokenStream>, TokenStream) {
        let mut generics = Vec::new();
        let mut params = Vec::new();
        let mut conversions = Vec::new();
        for (i, ty) in self.args.iter().enumerate() {
            let ident = format_ident!("a{i}");
            if type_is_fn(ty) {
                let f = format_ident!("__F{i}");
                generics.push(quote! { #f: ::majit_rlib::rffi::WrapFor<#ty, #invoke> });
                params.push(quote! { #ident: #f });
                conversions.push(quote! {
                    let #ident: #ty = ::majit_rlib::rffi::WrapFor::<#ty, #invoke>::_make_wrapper_for(#ident);
                });
            } else {
                params.push(quote! { #ident: #ty });
            }
        }
        let generics = if generics.is_empty() {
            quote! {}
        } else {
            quote! { <#(#generics),*> }
        };
        (generics, params, quote! { #(#conversions)* })
    }

    /// Publish the extern funcptr on `HELPER_FNADDRS`, the slice
    /// `jit_trace_fnaddrs` folds in (`merge_macro_helper_fnaddrs`). The path
    /// is `module_path!()::__rffi_fp_<name>`, which
    /// `register_macro_helper_trace_fnaddr` binds under the crate-stripped
    /// spelling `harvest_hints_from_llbcs` records for the funcptr.
    fn funcptr_fnaddr_registration(&self) -> TokenStream {
        let fp = format_ident!("__rffi_fp_{}", self.name);
        self.helper_fnaddr_registration(
            &fp,
            &fp,
            &format_ident!("__RFFI_FP_FNADDR_{}", self.name),
            &format_ident!("__rffi_register_fnaddr_{}", self.name),
        )
    }

    /// Same lookup path as [`Self::funcptr_fnaddr_registration`], pointing at
    /// the publishing `ccall_` so a host-extracted residual never panics.
    fn funcptr_fnaddr_registration_targeting(&self, target: &Ident) -> TokenStream {
        let fp = format_ident!("__rffi_fp_{}", self.name);
        self.helper_fnaddr_registration(
            &fp,
            target,
            &format_ident!("__RFFI_FP_FNADDR_{}", self.name),
            &format_ident!("__rffi_register_fnaddr_{}", self.name),
        )
    }

    /// Whether `#[dont_look_inside]` on `ccall_{name}` will emit a
    /// `__majit_call_target_*` HELPER_FNADDRS row under the same path.
    ///
    /// `trampoline_skip_reason` is the same gate `dont_look_inside` uses.
    /// A Path alias such as `crate::rffi::INT` / `libc::pid_t` skips, so
    /// those ccalls still need the wrapper row (`c_close`, `c_getpid`).
    /// A thin pointer result with no skipped args (`c_getlogin`) emits
    /// the adapter.
    fn ccall_dont_look_inside_emits_adapter(&self) -> bool {
        let call_name = format_ident!("ccall_{}", self.name);
        let (params, _) = self.params();
        let result = &self.result;
        let Ok(dummy) = syn::parse2::<syn::ItemFn>(quote! {
            unsafe fn #call_name(#(#params),*) -> #result {
                ::core::panic!()
            }
        }) else {
            return false;
        };
        crate::trampoline_skip_reason(&dummy, "dont_look_inside", &[]).is_none()
    }

    /// Publish `ccall_<name>` the same way. The path is
    /// `module_path!()::ccall_<name>`, the residual callee
    /// `register_macro_helper_trace_fnaddr` binds.
    fn ccall_fnaddr_registration(&self) -> TokenStream {
        let call_name = format_ident!("ccall_{}", self.name);
        self.helper_fnaddr_registration(
            &call_name,
            &call_name,
            &format_ident!("__RFFI_CCALL_FNADDR_{}", self.name),
            &format_ident!("__rffi_register_ccall_fnaddr_{}", self.name),
        )
    }

    fn helper_fnaddr_registration(
        &self,
        path_func: &Ident,
        target_func: &Ident,
        static_name: &Ident,
        ctor_name: &Ident,
    ) -> TokenStream {
        let arity = u8::try_from(self.args.len()).unwrap_or(u8::MAX);
        let abi = crate::trampoline_abi_from_types(&self.args, &self.result);
        quote! {
            #[cfg(not(target_arch = "wasm32"))]
            #[::majit_ir::linkme::distributed_slice(::majit_ir::helper_fnaddr::HELPER_FNADDRS)]
            #[linkme(crate = ::majit_ir::linkme)]
            #[allow(non_upper_case_globals)]
            static #static_name: ::majit_ir::helper_fnaddr::HelperFnAddr =
                ::majit_ir::helper_fnaddr::HelperFnAddr::new(
                    ::core::concat!(::core::module_path!(), "::", stringify!(#path_func)),
                    #target_func as *const (),
                    #arity,
                    #abi,
                );
            #[cfg(target_arch = "wasm32")]
            #[::ctor::ctor(unsafe)]
            fn #ctor_name() {
                ::majit_ir::helper_fnaddr::register(
                    ::core::concat!(::core::module_path!(), "::", stringify!(#path_func)),
                    #target_func as *const (),
                    #arity,
                    #abi,
                );
            }
        }
    }

    fn funcptr_path(&self) -> TokenStream {
        let fp = format_ident!("__rffi_fp_{}", self.name);
        quote! { #fp }
    }

    fn call_expr(&self, arg_names: &[Ident]) -> TokenStream {
        let path = self.funcptr_path();
        quote! { #path(#(#arg_names),*) }
    }

    fn funcptr_item(&self, nowrapper: bool) -> TokenStream {
        let result = &self.result;
        let rust_name = if nowrapper {
            self.name.clone()
        } else {
            format_ident!("__rffi_fp_{}", self.name)
        };
        let (fixed, variadic) = self.extern_params();
        let self_vis = &self.vis;
        let vis = if nowrapper {
            quote! { #self_vis }
        } else {
            quote! {}
        };
        let decl = if variadic && fixed.is_empty() {
            quote! { #vis fn #rust_name(...) -> #result; }
        } else if variadic {
            quote! { #vis fn #rust_name(#(#fixed),*, ...) -> #result; }
        } else {
            quote! { #vis fn #rust_name(#(#fixed),*) -> #result; }
        };
        let link_attrs = self.extern_link_attrs();
        let abi = self.extern_abi();
        quote! {
            unsafe extern #abi {
                #link_attrs
                #decl
            }
        }
    }

    /// The ABI string of the funcptr declaration. `calling_conv="win"` is
    /// `__stdcall` (`ll2ctypes` picks `ctypes.WinDLL`, `genc` emits
    /// `__stdcall`), which Rust spells `"system"`; every other convention is
    /// the C one.
    fn extern_abi(&self) -> LitStr {
        let abi = if self.calling_conv.as_deref() == Some("win") {
            "system"
        } else {
            "C"
        };
        LitStr::new(abi, Span::call_site())
    }

    /// An unconditional `#[link_name]` replaces `c_name`. Each `cfg_attr`
    /// link name is copied through, and `c_name` applies only where none of
    /// those predicates hold, so two `link_name` attributes are never both active.
    fn extern_link_attrs(&self) -> TokenStream {
        let c_name = if self.macro_name.is_some() {
            format!("pypy_macro_wrapper_{}", self.c_name)
        } else {
            self.c_name.clone()
        };
        if self.link_attrs.is_empty() {
            return quote! { #[link_name = #c_name] };
        }
        let user = self.link_attrs.iter().map(|attr| &attr.attr);
        let unconditional = self.link_attrs.iter().any(|attr| attr.cfg_pred.is_none());
        if unconditional {
            quote! { #(#user)* }
        } else {
            let preds = self
                .link_attrs
                .iter()
                .filter_map(|attr| attr.cfg_pred.as_ref());
            quote! {
                #(#user)*
                #[cfg_attr(not(any(#(#preds),*)), link_name = #c_name)]
            }
        }
    }

    fn extern_params(&self) -> (Vec<TokenStream>, bool) {
        let variadic = self.natural_arity != -1;
        let fixed_n = if variadic {
            usize::try_from(self.natural_arity).unwrap_or(self.args.len())
        } else {
            self.args.len()
        };
        let n = fixed_n.min(self.args.len());
        let fixed = if variadic {
            self.args
                .iter()
                .take(n)
                .enumerate()
                .map(|(i, ty)| {
                    let ident = format_ident!("a{i}");
                    quote! { #ident: #ty }
                })
                .collect()
        } else {
            self.params().0
        };
        (fixed, variadic)
    }
}

pub fn expand_jit_close_stack(item: TokenStream) -> TokenStream {
    match close_stack_marker(item) {
        Ok(tokens) => tokens,
        Err(err) => err.to_compile_error(),
    }
}

fn item_cfg_attrs(func: &syn::ItemFn) -> Vec<&syn::Attribute> {
    func.attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .collect()
}

fn close_stack_marker(item: TokenStream) -> syn::Result<TokenStream> {
    let file = syn::parse2::<syn::File>(item)?;
    let func = file.items.iter().find_map(|item| match item {
        syn::Item::Fn(func) => Some(func),
        _ => None,
    });
    let Some(func) = func else {
        return Err(syn::Error::new(
            Span::call_site(),
            "#[jit_close_stack] supports free functions",
        ));
    };
    let vis = &func.vis;
    let cfg_attrs = item_cfg_attrs(func);
    let marker = format_ident!("_gctransformer_hint_close_stack_{}", func.sig.ident);
    Ok(quote! {
        #file
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(non_upper_case_globals)]
        #vis const #marker: bool = true;
    })
}

pub fn expand_call_aroundstate_target(attr: TokenStream, item: TokenStream) -> TokenStream {
    match aroundstate_marker(attr, item) {
        Ok(tokens) => tokens,
        Err(err) => err.to_compile_error(),
    }
}

struct AroundStateAttr {
    funcptr: syn::Path,
    save_err: LitInt,
    abi: Option<LitStr>,
}

impl Parse for AroundStateAttr {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut funcptr = None;
        let mut save_err = None;
        let mut abi = None;
        while !input.is_empty() {
            let key = Ident::parse_any(input)?;
            input.parse::<Token![=]>()?;
            match key.to_string().as_str() {
                "funcptr" => funcptr = Some(input.parse()?),
                "save_err" => save_err = Some(input.parse()?),
                "abi" => abi = Some(input.parse()?),
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown call_aroundstate_target argument `{other}`"),
                    ));
                }
            }
            let _ = input.parse::<Token![,]>();
        }
        Ok(AroundStateAttr {
            funcptr: funcptr.ok_or_else(|| input.error("missing funcptr"))?,
            save_err: save_err.ok_or_else(|| input.error("missing save_err"))?,
            abi,
        })
    }
}

fn aroundstate_marker(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let args: AroundStateAttr = syn::parse2(attr)?;
    let file = syn::parse2::<syn::File>(item)?;
    let func = file.items.iter().find_map(|item| match item {
        syn::Item::Fn(func) => Some(func),
        _ => None,
    });
    let Some(func) = func else {
        return Err(syn::Error::new(
            Span::call_site(),
            "#[call_aroundstate_target] supports free functions",
        ));
    };
    let vis = &func.vis;
    let marker = format_ident!("_call_aroundstate_target_{}", func.sig.ident);
    let arg_tys = func.sig.inputs.iter().map(|arg| match arg {
        syn::FnArg::Typed(pat) => Ok(&pat.ty),
        syn::FnArg::Receiver(receiver) => Err(syn::Error::new_spanned(
            receiver,
            "#[call_aroundstate_target] supports free functions",
        )),
    });
    let mut tys = Vec::new();
    for ty in arg_tys {
        tys.push(ty?);
    }
    let ret = match &func.sig.output {
        syn::ReturnType::Default => quote! { () },
        syn::ReturnType::Type(_, ty) => quote! { #ty },
    };
    let funcptr = &args.funcptr;
    let save_err = &args.save_err;
    let abi = args
        .abi
        .unwrap_or_else(|| LitStr::new("C", Span::call_site()));
    let cfg_attrs = item_cfg_attrs(func);
    Ok(quote! {
        #file
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(non_upper_case_globals)]
        #vis const #marker: (unsafe extern #abi fn(#(#tys),*) -> #ret, i64) =
            (#funcptr, #save_err);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(input: &str) -> String {
        expand_llexternal(input.parse().unwrap())
            .unwrap()
            .to_string()
    }

    #[test]
    fn releasegil_emits_funcptr_valued_marker() {
        let out = expand(r#"c_foo = "foo", [i32], i32"#);
        assert!(out.contains("_random_effects_on_gcobjs_c_foo"), "{out}");
        assert!(out.contains("__rffi_fp_c_foo as * const ()"), "{out}");
        assert!(out.contains("_RANDOM_EFFECTS_ON_GCOBJS_c_foo"), "{out}");
        let no_gil = expand(
            r#"c_memcpy = "memcpy", [*mut u8, *const u8, usize], *mut u8, releasegil = false"#,
        );
        assert!(!no_gil.contains("_random_effects_on_gcobjs_"), "{no_gil}");
        let foreign = expand(r#"c_stat = "stat", [i32], i32, macro = true"#);
        assert!(
            foreign.contains("_random_effects_on_gcobjs_c_stat"),
            "{foreign}"
        );
        assert!(foreign.contains("pypy_macro_wrapper_stat"), "{foreign}");
        let path_err = expand_llexternal(
            r#"c_stat = "stat", [i32], i32, macro = libc::stat"#
                .parse()
                .unwrap(),
        );
        let msg = path_err.unwrap_err().to_string();
        assert!(
            msg.contains("`macro` is `true` or the C macro's name (`rffi.py llexternal`)"),
            "{msg}"
        );
    }

    #[test]
    fn type_is_fn_is_true_for_a_bare_fn_only() {
        let bare: Type = syn::parse_str("unsafe extern \"C\" fn(i32) -> i32").unwrap();
        assert!(type_is_fn(&bare));
        let ptr: Type = syn::parse_str("*const unsafe extern \"C\" fn()").unwrap();
        assert!(!type_is_fn(&ptr));
        let path: Type = syn::parse_str("CALLBACK_TP").unwrap();
        assert!(!type_is_fn(&path));
    }

    #[test]
    fn llexternal_wraps_a_bare_fn_arg_and_rejects_a_path() {
        let wrapped = expand(
            r#"c_qsort = "qsort", [VOIDP, SIZE_T, SIZE_T, unsafe extern "C" fn(VOIDP, VOIDP) -> INT], ()"#,
        );
        assert!(wrapped.contains("WrapFor"), "{wrapped}");
        assert!(wrapped.contains("_make_wrapper_for"), "{wrapped}");
        let hidden = expand(r#"c_prep = "prep", [CALLBACK_TP], INT"#);
        assert!(hidden.contains("_assert_not_functype"), "{hidden}");
    }

    #[test]
    fn elidable_llexternal_marks_the_c_funcptr() {
        let out = expand(
            r#"c_strlen = "strlen", [CCHARP], SIZE_T, sandboxsafe = true, elidable_function = true"#,
        );
        assert!(
            out.contains("_callable_elidable_function_c_strlen"),
            "{out}"
        );
        assert!(out.contains("_funcptr_canraise_false_c_strlen"), "{out}");
        let no_elidable = expand(r#"c_strlen = "strlen", [CCHARP], SIZE_T, sandboxsafe = true"#);
        assert!(
            !no_elidable.contains("_callable_elidable_function_"),
            "{no_elidable}"
        );
        assert!(
            no_elidable.contains("_funcptr_canraise_false_c_strlen"),
            "{no_elidable}"
        );
    }

    #[test]
    fn aroundstate_ccall_registers_the_wrapper() {
        // `rffi.py` `invoke_around_handlers`: `ccall_c_tzset` / `ccall_c_dup`.
        let tzset = expand(r#"c_tzset = "tzset", [], ()"#);
        assert!(tzset.contains("__RFFI_CCALL_FNADDR_c_tzset"), "{tzset}");
        assert!(tzset.contains("call_aroundstate_target"), "{tzset}");
        let dup = expand(r#"c_dup = "dup", [i32], i32, save_err = RFFI_SAVE_ERRNO"#);
        assert!(dup.contains("__RFFI_CCALL_FNADDR_c_dup"), "{dup}");
        assert!(dup.contains("call_aroundstate_target"), "{dup}");
    }

    #[test]
    fn dont_look_inside_save_err_pointer_ccall_does_not_register_the_wrapper() {
        // `rposix.py` `c_getlogin`: `releasegil=False`, `save_err=RFFI_SAVE_ERRNO`.
        // The adapter row is `#[dont_look_inside]` on the real expansion; a
        // wrapper row at the same path would disagree with `desc.get()`.
        // The sandbox stub has no adapter, so it still publishes the wrapper.
        let out = expand(
            r#"c_getlogin = "getlogin", [], *mut u8, releasegil = false, save_err = RFFI_SAVE_ERRNO"#,
        );
        let stub_marker = "any (not (feature = \"host_env\") , feature = \"sandbox\")";
        let fnaddr = "__RFFI_CCALL_FNADDR_c_getlogin";
        let dli = out.find("dont_look_inside").expect(&out);
        let stub = out.find(stub_marker).expect(&out);
        let row = out.find(fnaddr).expect(&out);
        assert!(
            dli < stub,
            "dont_look_inside is on the real expansion: {out}"
        );
        assert!(row > stub, "wrapper row is stub-only: {out}");
    }

    #[test]
    fn dont_look_inside_save_err_keeps_wrapper_when_adapter_is_skipped() {
        // `crate::rffi::INT` / `pid_t` are Path aliases `dont_look_inside`
        // cannot lower, so the wrapper row is the only HELPER_FNADDRS entry.
        let out = expand(
            r#"c_getpid = "getpid", [], pid_t, releasegil = false, save_err = RFFI_SAVE_ERRNO"#,
        );
        assert!(out.contains("dont_look_inside"), "{out}");
        assert!(out.contains("__RFFI_CCALL_FNADDR_c_getpid"), "{out}");
    }

    #[test]
    fn stub_keeps_the_funcptr_a_direct_wrapper_calls() {
        // `rposix.py` `c_strerror`: `releasegil=False`, no `save_err`.
        let stub_fp = "unsafe fn __rffi_fp_c_strerror";
        let out = expand(r#"c_strerror = "strerror", [INT], CCHARP, releasegil = false"#);
        let stub = out
            .find("any (not (feature = \"host_env\") , feature = \"sandbox\")")
            .expect(&out);
        assert!(out.find(stub_fp).expect(&out) > stub, "{out}");
        for bound_elsewhere in [
            // `ccall_` is the residual callee.
            r#"c_strerror = "strerror", [INT], CCHARP"#,
            r#"c_strerror = "strerror", [INT], CCHARP, releasegil = false, save_err = RFFI_SAVE_ERRNO"#,
            // No stub build.
            r#"c_strerror = "strerror", [INT], CCHARP, releasegil = false, sandboxsafe = true"#,
        ] {
            let out = expand(bound_elsewhere);
            assert!(!out.contains(stub_fp), "{out}");
        }
    }

    #[test]
    fn callback_parameter_must_be_unsafe_extern() {
        let out = expand(r#"c_f = "f", [extern "C" fn(i32) -> i32], INT"#);
        assert!(
            out.contains(
                r#"an llexternal callback parameter is a C function pointer: spell it `unsafe extern \"C\" fn(...)`"#
            ),
            "{out}"
        );
    }
}
