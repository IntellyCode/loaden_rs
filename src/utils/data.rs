/// Base trait for operation data exchanged via Context buffers.
pub trait Data: PartialEq {
    /// Return a JSON representation of this data item.
    fn get_data(&self) -> serde_json::Value;
}
