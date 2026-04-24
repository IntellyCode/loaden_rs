/// Base trait for operation data exchanged via Context buffers.
///
/// Implementors must provide `PartialEq` (as a supertrait) and `get_data`,
/// mirroring the Python abstract base class `Data`.
pub trait Data: PartialEq {
    /// Return a JSON representation of this data item.
    fn get_data(&self) -> serde_json::Value;
}
