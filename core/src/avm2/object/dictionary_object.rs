//! Object representation for `flash.utils.Dictionary`

use crate::avm2::Error;
use crate::avm2::activation::Activation;
use crate::avm2::dynamic_map::{DynamicKey, DynamicMap};
use crate::avm2::object::script_object::ScriptObjectData;
use crate::avm2::object::{ClassObject, Object, TObject, WeakObject};
use crate::avm2::value::Value;
use crate::string::AvmString;
use core::fmt;
use gc_arena::barrier::unlock;
use gc_arena::lock::RefLock;
use gc_arena::{Collect, Gc, GcWeak, Mutation};
use ruffle_common::utils::HasPrefixField;
use std::cell::Cell;
use std::hash::{Hash, Hasher};

// AVM2 coerces enumeration cursors to signed int; bit 31 would end iteration.
const WEAK_ENUM_BIT: u32 = 1 << 30;

/// Weak object key wrapper hashed and compared by stable GC allocation address.
///
/// While a `GcWeak` exists inside the table, `gc-arena` keeps its allocation
/// box reserved so no distinct live `Object` can reuse the same pointer.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
struct WeakObjectKey<'gc>(WeakObject<'gc>);

impl PartialEq for WeakObjectKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0.as_ptr(), other.0.as_ptr())
    }
}

impl Eq for WeakObjectKey<'_> {}

impl Hash for WeakObjectKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_ptr().hash(state);
    }
}

/// A class instance allocator that allocates Dictionary objects.
pub fn dictionary_allocator<'gc>(
    class: ClassObject<'gc>,
    activation: &mut Activation<'_, 'gc>,
) -> Result<Object<'gc>, Error<'gc>> {
    let base = ScriptObjectData::new(class);

    Ok(DictionaryObject(Gc::new(
        activation.gc(),
        DictionaryObjectData {
            base,
            weak_keys: Cell::new(false),
            weak_values: RefLock::new(DynamicMap::new()),
        },
    ))
    .into())
}

/// An object that allows associations between objects and values.
///
/// This is implemented by way of "object space", parallel to the property
/// space that ordinary properties live in. This space has no namespaces, and
/// keys are objects instead of strings.
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct DictionaryObject<'gc>(pub Gc<'gc, DictionaryObjectData<'gc>>);

#[derive(Clone, Collect, Copy, Debug)]
#[collect(no_drop)]
pub struct DictionaryObjectWeak<'gc>(pub GcWeak<'gc, DictionaryObjectData<'gc>>);

impl fmt::Debug for DictionaryObject<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictionaryObject")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

#[derive(Clone, Collect, HasPrefixField)]
#[collect(no_drop)]
#[repr(C, align(8))]
pub struct DictionaryObjectData<'gc> {
    /// Base script object (stores string/uint keys, plus strong object keys when `!weak_keys`)
    base: ScriptObjectData<'gc>,
    /// Whether object keys are stored weakly (`new Dictionary(true)`).
    weak_keys: Cell<bool>,
    /// Weakly-keyed object space, used when `weak_keys` is true.
    weak_values: RefLock<DynamicMap<WeakObjectKey<'gc>, Value<'gc>>>,
}

impl<'gc> DictionaryObject<'gc> {
    pub fn has_weak_keys(self) -> bool {
        self.0.weak_keys.get()
    }

    /// Enables weak object keys on this dictionary, migrating any existing
    /// object-keyed entries out of the strong dynamic property map.
    pub fn enable_weak_keys(self, mc: &Mutation<'gc>) {
        if self.0.weak_keys.replace(true) {
            return;
        }
        let mut migrated = Vec::new();
        {
            let base = self.base();
            let mut strong = base.values_mut(mc);
            strong.retain(|k, prop| {
                if let DynamicKey::Object(obj) = *k {
                    migrated.push((WeakObjectKey(obj.downgrade()), prop.value));
                    false
                } else {
                    true
                }
            });
        }
        if !migrated.is_empty() {
            let write = Gc::write(mc, self.0);
            let mut weak_map = unlock!(write, DictionaryObjectData, weak_values).borrow_mut();
            for (k, v) in migrated {
                weak_map.insert(k, v);
            }
        }
    }

    /// Removes entries whose weak object keys have been collected by the GC.
    pub fn prune_dead_weak_keys(self, mc: &Mutation<'gc>) -> usize {
        if !self.has_weak_keys() || self.0.weak_values.borrow().is_empty() {
            return 0;
        }
        let write = Gc::write(mc, self.0);
        let mut weak_map = unlock!(write, DictionaryObjectData, weak_values).borrow_mut();
        let before = weak_map.len();
        weak_map.retain(|k, _| k.0.upgrade(mc).is_some());
        before - weak_map.len()
    }

    /// Retrieve a value in the dictionary's object space.
    pub fn get_property_by_object(self, name: Object<'gc>) -> Value<'gc> {
        if self.has_weak_keys() {
            self.0
                .weak_values
                .borrow()
                .get(&WeakObjectKey(name.downgrade()))
                .map(|v| v.value)
                .unwrap_or(Value::Undefined)
        } else {
            self.base()
                .values()
                .get(&DynamicKey::Object(name))
                .map(|v| v.value)
                .unwrap_or(Value::Undefined)
        }
    }

    /// Set a value in the dictionary's object space.
    pub fn set_property_by_object(self, name: Object<'gc>, value: Value<'gc>, mc: &Mutation<'gc>) {
        if self.has_weak_keys() {
            let write = Gc::write(mc, self.0);
            unlock!(write, DictionaryObjectData, weak_values)
                .borrow_mut()
                .insert(WeakObjectKey(name.downgrade()), value);
        } else {
            self.base()
                .values_mut(mc)
                .insert(DynamicKey::Object(name), value);
        }
    }

    /// Delete a value from the dictionary's object space.
    pub fn delete_property_by_object(self, name: Object<'gc>, mc: &Mutation<'gc>) {
        if self.has_weak_keys() {
            let write = Gc::write(mc, self.0);
            unlock!(write, DictionaryObjectData, weak_values)
                .borrow_mut()
                .remove(&WeakObjectKey(name.downgrade()));
        } else {
            self.base().values_mut(mc).remove(&DynamicKey::Object(name));
        }
    }

    pub fn has_property_by_object(self, name: Object<'gc>) -> bool {
        if self.has_weak_keys() {
            self.0
                .weak_values
                .borrow()
                .contains_key(&WeakObjectKey(name.downgrade()))
        } else {
            self.base().values().contains_key(&DynamicKey::Object(name))
        }
    }

    fn next_live_weak_enumerant(self, mut weak_index: usize, mc: &Mutation<'gc>) -> u32 {
        let weak_map = self.0.weak_values.borrow();
        while let Some(next_idx) = weak_map.next(weak_index) {
            if let Some(key) = weak_map.key_at(next_idx)
                && key.0.upgrade(mc).is_some()
            {
                return if next_idx < WEAK_ENUM_BIT as usize {
                    WEAK_ENUM_BIT | next_idx as u32
                } else {
                    0
                };
            }
            weak_index = next_idx;
        }
        0
    }
}

impl<'gc> TObject<'gc> for DictionaryObject<'gc> {
    fn gc_base(&self) -> Gc<'gc, ScriptObjectData<'gc>> {
        HasPrefixField::as_prefix_gc(self.0)
    }

    // Calling `setPropertyIsEnumerable` on a `Dictionary` has no effect -
    // stringified properties are always enumerable.
    fn set_local_property_is_enumerable(
        &self,
        _mc: &Mutation<'gc>,
        _name: AvmString<'gc>,
        _is_enumerable: bool,
    ) {
    }

    fn get_next_enumerant(
        self,
        last_index: u32,
        activation: &mut Activation<'_, 'gc>,
    ) -> Result<u32, Error<'gc>> {
        if !self.has_weak_keys() {
            return Ok(self.base().get_next_enumerant(last_index));
        }

        let mc = activation.gc();
        if last_index == 0 {
            self.prune_dead_weak_keys(mc);
            let next_base = self.base().get_next_enumerant(0);
            if (1..WEAK_ENUM_BIT).contains(&next_base) {
                return Ok(next_base);
            }
            return Ok(self.next_live_weak_enumerant(0, mc));
        }

        if (last_index & WEAK_ENUM_BIT) == 0 {
            let next_base = self.base().get_next_enumerant(last_index);
            if (1..WEAK_ENUM_BIT).contains(&next_base) {
                return Ok(next_base);
            }
            return Ok(self.next_live_weak_enumerant(0, mc));
        }

        let weak_index = (last_index & !WEAK_ENUM_BIT) as usize;
        Ok(self.next_live_weak_enumerant(weak_index, mc))
    }

    fn get_enumerant_name(
        self,
        index: u32,
        activation: &mut Activation<'_, 'gc>,
    ) -> Result<Value<'gc>, Error<'gc>> {
        if self.has_weak_keys() && (index & WEAK_ENUM_BIT) != 0 {
            let weak_index = (index & !WEAK_ENUM_BIT) as usize;
            let key = self.0.weak_values.borrow().key_at(weak_index).copied();
            if let Some(key) = key
                && let Some(obj) = key.0.upgrade(activation.gc())
            {
                return Ok(Value::Object(obj));
            }
            return Ok(Value::Undefined);
        }

        Ok(self.base().get_enumerant_name(index).unwrap_or(Value::Null))
    }

    fn get_enumerant_value(
        self,
        index: u32,
        _activation: &mut Activation<'_, 'gc>,
    ) -> Result<Value<'gc>, Error<'gc>> {
        if self.has_weak_keys() && (index & WEAK_ENUM_BIT) != 0 {
            let weak_index = (index & !WEAK_ENUM_BIT) as usize;
            return Ok(self
                .0
                .weak_values
                .borrow()
                .value_at(weak_index)
                .copied()
                .unwrap_or(Value::Undefined));
        }

        Ok(*self
            .base()
            .values()
            .value_at(index as usize)
            .unwrap_or(&Value::Undefined))
    }
}
