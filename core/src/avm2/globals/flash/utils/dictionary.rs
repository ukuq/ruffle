use crate::avm2::Error;
use crate::avm2::activation::Activation;
use crate::avm2::function::FunctionArgs;
pub use crate::avm2::object::dictionary_allocator;
use crate::avm2::value::Value;

/// Implements `Dictionary.initWeakKeys`
pub fn init_weak_keys<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Value<'gc>,
    _args: FunctionArgs<'_, 'gc>,
) -> Result<Value<'gc>, Error<'gc>> {
    if let Some(dict) = this.as_object().and_then(|o| o.as_dictionary_object()) {
        dict.enable_weak_keys(activation.gc());
        activation.context.avm2.register_weak_dictionary(dict);
    }
    Ok(Value::Undefined)
}
