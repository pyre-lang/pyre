//! time module — PyPy: pypy/module/time/

pub mod interp_time;
pub mod timeutils;

use interp_time as t;

crate::py_module! {
    "time",
    interpleveldefs: {
        // `app_time.py class struct_time` — exposed as `time.struct_time`.
        "struct_time" => t::struct_time_type(),
        // `interp_time.py:290` — 9 base fields plus tm_zone/tm_gmtoff when
        // the platform's `struct tm` carries them (always on the Unix
        // targets pyre supports).
        "_STRUCT_TM_ITEMS" => pyre_object::w_int_new(t::STRUCT_TM_ITEMS),
        "timezone"    => pyre_object::w_int_new(0),
        "altzone"     => pyre_object::w_int_new(0),
        "daylight"    => pyre_object::w_int_new(0),
        "tzname"      => pyre_object::w_tuple_new(vec![
            pyre_object::w_str_new("UTC"),
            pyre_object::w_str_new("UTC"),
        ]),
    },
    interp2app: {
        "time"            => t::time,
        "time_ns"         => t::time_ns,
        "monotonic"       => t::monotonic,
        "monotonic_ns"    => t::monotonic_ns,
        "sleep"           => t::sleep,
        "perf_counter"    => t::perf_counter,
        "perf_counter_ns" => t::perf_counter_ns,
        "process_time"    => t::process_time,
        "process_time_ns" => t::process_time_ns,
        "_get_time_info"  => t::get_time_info,
        "localtime"       => t::localtime,
        "gmtime"          => t::gmtime,
        "strftime"        => t::strftime,
        "mktime"          => t::mktime,
        "asctime"         => t::asctime,
        "ctime"           => t::ctime,
        // `strptime`/`get_clock_info` are `app_time.py` app-level functions,
        // demoted here to non-binding module builtins: stored on a class they
        // do not bind, and they take positional arguments only.
        "strptime"        => t::strptime,
        "get_clock_info"  => t::get_clock_info,
    },
    extra_init: |ns| {
        // POSIX clock identifiers + clock_gettime / clock_getres
        // (Unix host_env path only — Windows uses different timers and
        // CPython exposes a different surface there.)
        #[cfg(all(unix, feature = "host_env"))]
        {
            if majit_rlib::rtime::HAS_CLOCK_GETTIME_RUNTIME {
                crate::__pyre_store!(ns, "clock_gettime", crate::gateway::with_module(
                    "time",
                    crate::interp2app!("clock_gettime", t::clock_gettime),
                ));
                crate::__pyre_store!(ns, "clock_gettime_ns", crate::gateway::with_module(
                    "time",
                    crate::interp2app!("clock_gettime_ns", t::clock_gettime_ns),
                ));
                #[cfg(not(target_os = "redox"))]
                {
                    crate::__pyre_store!(ns, "clock_getres", crate::gateway::with_module(
                        "time",
                        crate::interp2app!("clock_getres", t::clock_getres),
                    ));
                    // clock_settime{,_ns} set the system clock (a privileged
                    // syscall that escapes mediation); omit them under sandbox.
                    #[cfg(not(feature = "sandbox"))]
                    {
                        crate::__pyre_store!(ns, "clock_settime", crate::gateway::with_module(
                            "time",
                            crate::interp2app!("clock_settime", t::clock_settime),
                        ));
                        crate::__pyre_store!(ns, "clock_settime_ns", crate::gateway::with_module(
                            "time",
                            crate::interp2app!("clock_settime_ns", t::clock_settime_ns),
                        ));
                    }
                }
                // `Module` walks `rtime.ALL_DEFINED_CLOCKS` and wraps each.
                for (name, val) in majit_rlib::rtime::all_defined_clocks() {
                    crate::__pyre_store!(ns, name, pyre_object::w_int_new(val as i64));
                }
                // [3.15-spec] `time.CLOCK_MONOTONIC_RAW_APPROX` /
                // `CLOCK_UPTIME_RAW` / `CLOCK_UPTIME_RAW_APPROX`:
                // `Modules/timemodule.c` `PyModule_AddIntMacro` under
                // `#ifdef CLOCK_UPTIME_RAW`. `rtime.constant_names` does not
                // list them, so `ALL_DEFINED_CLOCKS` omits them.
                #[cfg(target_vendor = "apple")]
                for (name, val) in [
                    ("CLOCK_MONOTONIC_RAW_APPROX", libc::CLOCK_MONOTONIC_RAW_APPROX as i64),
                    ("CLOCK_UPTIME_RAW", libc::CLOCK_UPTIME_RAW as i64),
                    ("CLOCK_UPTIME_RAW_APPROX", libc::CLOCK_UPTIME_RAW_APPROX as i64),
                ] {
                    crate::__pyre_store!(ns, name, pyre_object::w_int_new(val));
                }
                // `interp_time.HAS_THREAD_TIME` on POSIX:
                // `HAS_CLOCK_GETTIME_RUNTIME and CLOCK_PROCESS_CPUTIME_ID is not None`.
                if majit_rlib::rtime::CLOCK_PROCESS_CPUTIME_ID.is_some() {
                    crate::__pyre_store!(ns, "thread_time", crate::gateway::with_module(
                        "time",
                        crate::interp2app!("thread_time", t::thread_time),
                    ));
                    crate::__pyre_store!(ns, "thread_time_ns", crate::gateway::with_module(
                        "time",
                        crate::interp2app!("thread_time_ns", t::thread_time_ns),
                    ));
                }
            }
        }
        // `Module.startup` calls `_init_timezone`, and exposes `tzset` on
        // every POSIX build.  Both read host timezone state ($TZ,
        // /etc/localtime) outside the controller, so under sandbox the four
        // timezone attributes stay at the UTC interplevel defaults and tzset
        // is not exposed — matching the tz-dependent stubs installed below.
        // `init_timezone` roots `ns` itself; the wrapper stays because this
        // block still stores `tzset` on `ns` after the call.
        #[cfg(all(unix, not(feature = "sandbox")))]
        {
            // `_init_timezone` can collect. `with_roots!` reloads this
            // caller's `ns` after that call; the `tzset` store uses that word.
            pyre_object::with_roots!(ns => t::init_timezone(ns));
            crate::__pyre_store!(ns, "tzset", crate::gateway::with_module(
                "time",
                crate::interp2app!("tzset", t::tzset),
            ));
        }
        // Windows `_init_timezone` calls `_tzset` then `_get_timezone` /
        // `_get_daylight` / `_get_tzname` from the same CRT.  `tzset` stays
        // absent: it is the POSIX call that rereads `$TZ`.
        // `init_timezone` roots `ns` itself; the wrapper stays because this
        // block still stores `thread_time` / `thread_time_ns` on `ns` after
        // the call.
        #[cfg(all(windows, feature = "host_env", not(feature = "sandbox")))]
        {
            // `_init_timezone` can collect. `with_roots!` reloads this
            // caller's `ns` after that call; the stores below use that word.
            pyre_object::with_roots!(ns => t::init_timezone(ns));
            // `GetThreadTimes` is unconditional on Windows, so `thread_time`
            // is published there for the same reason the Unix arm publishes
            // it wherever `CLOCK_THREAD_CPUTIME_ID` exists.
            crate::__pyre_store!(ns, "thread_time", crate::gateway::with_module(
                "time",
                crate::interp2app!("thread_time", t::thread_time),
            ));
            crate::__pyre_store!(ns, "thread_time_ns", crate::gateway::with_module(
                "time",
                crate::interp2app!("thread_time_ns", t::thread_time_ns),
            ));
        }
        // localtime/mktime/ctime/strftime consult $TZ + /etc/localtime (and
        // the LC_TIME locale DB), reading host state outside the controller;
        // gmtime (UTC) and asctime (fixed C format) stay pure.
        #[cfg(feature = "sandbox")]
        {
            fn tz_unavailable(
                _: &[pyre_object::PyObjectRef],
            ) -> Result<pyre_object::PyObjectRef, crate::PyError> {
                Err(crate::host_seam::stub("this time function"))
            }
            for name in ["localtime", "mktime", "ctime", "strftime"] {
                crate::__pyre_store!(ns, name, crate::make_builtin_function(name, tz_unavailable));
            }
        }
        #[cfg(not(all(unix, feature = "host_env")))]
        let _ = ns;
    }
}
