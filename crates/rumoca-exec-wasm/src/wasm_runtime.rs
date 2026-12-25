//! Direct browser-engine execution sharing the caller's wasm_bindgen memory.

use crate::{WasmCompileError, emit::MathImport};

pub(super) struct WasmKernelRuntime {
    eval_function: js_sys::Function,
}

impl WasmKernelRuntime {
    pub(super) fn new(module_bytes: &[u8]) -> Result<Self, WasmCompileError> {
        Self::new_named(module_bytes, "eval_residual")
    }

    pub(super) fn new_named(module_bytes: &[u8], export: &str) -> Result<Self, WasmCompileError> {
        let mut entries = Self::new_entries(module_bytes, &[export])?;
        entries
            .pop()
            .ok_or_else(|| WasmCompileError::Backend(format!("missing {export} export")))
    }

    /// Instantiate once; each entry keeps the shared instance alive.
    pub(super) fn new_entries<S: AsRef<str>>(
        module_bytes: &[u8],
        exports: &[S],
    ) -> Result<Vec<Self>, WasmCompileError> {
        let instance = instantiate(module_bytes)?;
        exports
            .iter()
            .map(|export| {
                Ok(Self {
                    eval_function: exported_function(&instance, export.as_ref())?,
                })
            })
            .collect()
    }

    pub(super) fn call(
        &self,
        y: &[f64],
        p: &[f64],
        t: f64,
        seed: Option<&[f64]>,
        out: &mut [f64],
    ) -> Result<(), WasmCompileError> {
        let _call = rumoca_core::browser_profile::Span::new("kernel_bridge_call");
        use wasm_bindgen::JsValue;

        let y_ptr = ptr_to_wasm_i32(y.as_ptr())?;
        let p_ptr = ptr_to_wasm_i32(p.as_ptr())?;
        let seed_ptr = match seed {
            Some(values) => ptr_to_wasm_i32(values.as_ptr())?,
            None => 0u32,
        };
        let out_ptr = ptr_to_wasm_i32(out.as_ptr())?;

        self.eval_function
            .call5(
                &JsValue::NULL,
                &JsValue::from_f64(y_ptr as f64),
                &JsValue::from_f64(p_ptr as f64),
                &JsValue::from_f64(t),
                &JsValue::from_f64(seed_ptr as f64),
                &JsValue::from_f64(out_ptr as f64),
            )
            .map_err(|err| WasmCompileError::Backend(format!("kernel call failed: {err:?}")))?;
        Ok(())
    }
    pub(super) fn call_private(
        &self,
        y: &[f64],
        p: &[f64],
        time: f64,
        scratch: &mut [f64],
    ) -> Result<u32, WasmCompileError> {
        self.call_status(y, p, time, scratch)
    }

    pub(super) fn call_assignments(
        &self,
        y: &mut [f64],
        p: &[f64],
        time: f64,
        scratch: &mut [f64],
    ) -> Result<u32, WasmCompileError> {
        self.call_status(y, p, time, scratch)
    }

    pub(super) fn call_typed(
        &self,
        input: &[u64],
        output: &mut [u64],
        scratch: &mut [u64],
    ) -> Result<u32, WasmCompileError> {
        let _call = rumoca_core::browser_profile::Span::new("kernel_bridge_call");
        use wasm_bindgen::JsValue;
        let input_ptr = ptr_to_wasm_i32(input.as_ptr())?;
        let output_ptr = ptr_to_wasm_i32(output.as_ptr())?;
        let scratch_ptr = ptr_to_wasm_i32(scratch.as_ptr())?;
        let result = self
            .eval_function
            .call3(
                &JsValue::NULL,
                &JsValue::from_f64(f64::from(input_ptr)),
                &JsValue::from_f64(f64::from(output_ptr)),
                &JsValue::from_f64(f64::from(scratch_ptr)),
            )
            .map_err(|error| WasmCompileError::Backend(format!("typed call failed: {error:?}")))?;
        status_value(result)
    }

    pub(super) fn call_native(
        &self,
        y: &mut [f64],
        p: &[f64],
        time: f64,
        scratch: &mut [u64],
        lanes: &mut [u64],
    ) -> Result<u32, WasmCompileError> {
        let _call = rumoca_core::browser_profile::Span::new("kernel_bridge_call");
        use wasm_bindgen::JsValue;
        let y_ptr = ptr_to_wasm_i32(y.as_ptr())?;
        let p_ptr = ptr_to_wasm_i32(p.as_ptr())?;
        let scratch_ptr = ptr_to_wasm_i32(scratch.as_ptr())?;
        let lanes_ptr = if lanes.is_empty() {
            0
        } else {
            ptr_to_wasm_i32(lanes.as_ptr())?
        };
        let result = self
            .eval_function
            .call5(
                &JsValue::NULL,
                &JsValue::from_f64(f64::from(y_ptr)),
                &JsValue::from_f64(f64::from(p_ptr)),
                &JsValue::from_f64(time),
                &JsValue::from_f64(f64::from(scratch_ptr)),
                &JsValue::from_f64(f64::from(lanes_ptr)),
            )
            .map_err(|error| {
                WasmCompileError::Backend(format!("native assignment call failed: {error:?}"))
            })?;
        status_value(result)
    }

    fn call_status(
        &self,
        y: &[f64],
        p: &[f64],
        time: f64,
        scratch: &mut [f64],
    ) -> Result<u32, WasmCompileError> {
        let _call = rumoca_core::browser_profile::Span::new("kernel_bridge_call");
        use wasm_bindgen::JsValue;
        let y_ptr = ptr_to_wasm_i32(y.as_ptr())?;
        let p_ptr = ptr_to_wasm_i32(p.as_ptr())?;
        let scratch_ptr = ptr_to_wasm_i32(scratch.as_ptr())?;
        let result = self
            .eval_function
            .call5(
                &JsValue::NULL,
                &JsValue::from_f64(f64::from(y_ptr)),
                &JsValue::from_f64(f64::from(p_ptr)),
                &JsValue::from_f64(time),
                &JsValue::from_f64(f64::from(scratch_ptr)),
                &JsValue::from_f64(0.0),
            )
            .map_err(|error| {
                WasmCompileError::Backend(format!("assignment call failed: {error:?}"))
            })?;
        status_value(result)
    }
}

/// Instances kept for reuse. A module holds no state of its own (every value
/// it reads or writes sits in the caller's memory, passed by pointer), so the
/// sessions of one model, which emit identical modules, share one instance
/// instead of one each. The browser admits only about a hundred live
/// instances; a session builds a dozen or more, and a page keeps several
/// sessions open.
const INSTANCE_CACHE_LIMIT: usize = 32;

thread_local! {
    static INSTANCES: std::cell::RefCell<Vec<(Vec<u8>, js_sys::WebAssembly::Instance)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn instantiate(
    module_bytes: &[u8],
) -> Result<js_sys::WebAssembly::Instance, WasmCompileError> {
    let cached = INSTANCES.with(|cache| {
        let mut cache = cache.borrow_mut();
        let at = cache
            .iter()
            .position(|(bytes, _)| bytes.as_slice() == module_bytes)?;
        // Most recently used last, so the oldest is the one to drop.
        let entry = cache.remove(at);
        let instance = entry.1.clone();
        cache.push(entry);
        Some(instance)
    });
    if let Some(instance) = cached {
        return Ok(instance);
    }
    let instance = instantiate_imports(module_bytes, None)?;
    INSTANCES.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= INSTANCE_CACHE_LIMIT {
            cache.remove(0);
        }
        cache.push((module_bytes.to_vec(), instance.clone()));
    });
    Ok(instance)
}

#[cfg(feature = "precompiled-programs")]
pub(crate) fn instantiate_with_operations(
    module_bytes: &[u8],
    operations: &js_sys::Object,
) -> Result<js_sys::WebAssembly::Instance, WasmCompileError> {
    instantiate_imports(module_bytes, Some(operations))
}

fn instantiate_imports(
    module_bytes: &[u8],
    operations: Option<&js_sys::Object>,
) -> Result<js_sys::WebAssembly::Instance, WasmCompileError> {
    let _instantiate =
        rumoca_core::browser_profile::Span::new("kernel_module_compile_and_instantiate");
    use js_sys::Object;
    use js_sys::Reflect;
    use js_sys::Uint8Array;
    use js_sys::WebAssembly;
    use wasm_bindgen::JsValue;

    let wasm_bytes = Uint8Array::from(module_bytes);
    let module = WebAssembly::Module::new(&wasm_bytes.into())
        .map_err(|err| WasmCompileError::Backend(format!("module create failed: {err:?}")))?;

    let imports = Object::new();
    let env = Object::new();
    Reflect::set(&env, &JsValue::from_str("memory"), &wasm_bindgen::memory())
        .map_err(|err| WasmCompileError::Backend(format!("memory import set failed: {err:?}")))?;
    install_math_abi(&env)?;
    install_arena(&module, &env)?;

    Reflect::set(&imports, &JsValue::from_str("env"), &env)
        .map_err(|err| WasmCompileError::Backend(format!("env import set failed: {err:?}")))?;

    if let Some(operations) = operations {
        Reflect::set(&imports, &JsValue::from_str("operation"), operations).map_err(|err| {
            WasmCompileError::Backend(format!("operation import set failed: {err:?}"))
        })?;
    }
    WebAssembly::Instance::new(&module, &imports)
        .map_err(|err| WasmCompileError::Backend(format!("module instantiate failed: {err:?}")))
}

thread_local! {
    // One scratch memory serves every module's tensor registers. A module that
    // defined its own would reserve address space for itself, and the engine
    // refuses new instances after a few dozen of them.
    static ARENA: std::cell::RefCell<Option<js_sys::WebAssembly::Memory>> = const { std::cell::RefCell::new(None) };
}

/// Bind a module's `arena<pages>` import to the shared scratch memory, grown to
/// at least that many pages.
fn install_arena(
    module: &js_sys::WebAssembly::Module,
    env: &js_sys::Object,
) -> Result<(), WasmCompileError> {
    use js_sys::Reflect;
    use wasm_bindgen::{JsCast, JsValue};

    let fail = |what: &str, err: JsValue| WasmCompileError::Backend(format!("{what}: {err:?}"));
    for import in js_sys::WebAssembly::Module::imports(module).iter() {
        let name = Reflect::get(&import, &JsValue::from_str("name"))
            .ok()
            .and_then(|name| name.as_string())
            .unwrap_or_default();
        let Some(pages) = name
            .strip_prefix("arena")
            .and_then(|pages| pages.parse::<u32>().ok())
        else {
            continue;
        };
        let memory = ARENA.with(
            |slot| -> Result<js_sys::WebAssembly::Memory, WasmCompileError> {
                let mut slot = slot.borrow_mut();
                if slot.is_none() {
                    let descriptor = js_sys::Object::new();
                    Reflect::set(&descriptor, &"initial".into(), &JsValue::from_f64(1.0))
                        .map_err(|e| fail("arena descriptor", e))?;
                    *slot = Some(
                        js_sys::WebAssembly::Memory::new(&descriptor)
                            .map_err(|e| fail("arena create failed", e))?,
                    );
                }
                let memory = slot.clone().expect("arena just created");
                let have = memory
                    .buffer()
                    .unchecked_into::<js_sys::ArrayBuffer>()
                    .byte_length()
                    / 65536;
                if have < pages {
                    memory.grow(pages - have);
                }
                Ok(memory)
            },
        )?;
        Reflect::set(env, &JsValue::from_str(&name), &memory)
            .map_err(|e| fail("arena import set failed", e))?;
    }
    Ok(())
}

pub(crate) fn status_value(result: wasm_bindgen::JsValue) -> Result<u32, WasmCompileError> {
    let value = result
        .as_f64()
        .filter(|value| {
            value.is_finite()
                && value.trunc() == *value
                && *value >= f64::from(i32::MIN)
                && *value <= f64::from(i32::MAX)
        })
        .ok_or_else(|| {
            WasmCompileError::Backend("WASM export returned invalid i32 status".into())
        })?;
    Ok(value as i32 as u32)
}

/// Import every math ABI symbol from this module's own exports, so the browser
/// evaluates the same `libm` routines as the native guest and not the engine's
/// `Math`, whose edge cases and last-ulp results differ.
fn install_math_abi(env: &js_sys::Object) -> Result<(), WasmCompileError> {
    use js_sys::Reflect;
    use wasm_bindgen::JsValue;

    let exports = wasm_bindgen::exports();
    for import in MathImport::ALL {
        let name = import.symbol();
        let export = format!("rumoca_math_{name}");
        let function = Reflect::get(&exports, &JsValue::from_str(&export)).map_err(|err| {
            WasmCompileError::Backend(format!("math export {name} missing: {err:?}"))
        })?;
        Reflect::set(env, &JsValue::from_str(name), &function)
            .map(|_| ())
            .map_err(|err| {
                WasmCompileError::Backend(format!("failed setting math import {name}: {err:?}"))
            })?;
    }
    Ok(())
}

pub(crate) fn ptr_to_wasm_i32<T>(ptr: *const T) -> Result<u32, WasmCompileError> {
    u32::try_from(ptr as usize)
        .map_err(|_| WasmCompileError::Backend("pointer offset does not fit wasm32".to_string()))
}

/// The function keeps its original Wasm instance alive, including direct imports.
pub(crate) fn exported_function(
    instance: &js_sys::WebAssembly::Instance,
    export: &str,
) -> Result<js_sys::Function, WasmCompileError> {
    use wasm_bindgen::{JsCast, JsValue};
    let value = js_sys::Reflect::get(&instance.exports(), &JsValue::from_str(export))
        .map_err(|err| WasmCompileError::Backend(format!("missing eval export: {err:?}")))?;
    value.dyn_into::<js_sys::Function>().map_err(|_| {
        WasmCompileError::Backend(format!("{export} export is not a callable function"))
    })
}
