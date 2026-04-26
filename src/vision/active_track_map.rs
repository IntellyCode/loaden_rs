use std::collections::HashMap;

/// Bidirectional person ↔ track association map.
pub struct PersonTrackMap {
    person_to_track: HashMap<i64, i64>,
    track_to_person: HashMap<i64, i64>,
}

impl PersonTrackMap {
    #[must_use]
    pub fn new() -> Self {
        Self { person_to_track: HashMap::new(), track_to_person: HashMap::new() }
    }

    /// Assign one active track to one person, replacing any previous association.
    pub fn assign(&mut self, person_id: i64, track_id: i64) {
        if let Some(&old_track) = self.person_to_track.get(&person_id) {
            self.track_to_person.remove(&old_track);
        }
        if let Some(&old_person) = self.track_to_person.get(&track_id) {
            self.person_to_track.remove(&old_person);
        }
        self.person_to_track.insert(person_id, track_id);
        self.track_to_person.insert(track_id, person_id);
        tracing::debug!("Active track assigned: person {} -> track {}", person_id, track_id);
    }

    /// Assign multiple person-track pairs by zipping the slices.
    pub fn assign_batch(&mut self, person_ids: &[i64], track_ids: &[i64]) {
        for (&person_id, &track_id) in person_ids.iter().zip(track_ids.iter()) {
            self.assign(person_id, track_id);
        }
    }

    /// Remove an association by track ID.
    ///
    /// # Panics
    /// Panics if `track_id` is not present.
    pub fn remove_track(&mut self, track_id: i64) {
        let person_id = self.track_to_person.remove(&track_id).expect("track_id not in map");
        self.person_to_track.remove(&person_id);
        tracing::debug!("Active track removed: track {}", track_id);
    }

    /// Remove an association by person ID.
    ///
    /// # Panics
    /// Panics if `person_id` is not present.
    pub fn remove_person(&mut self, person_id: i64) {
        let track_id = self.person_to_track.remove(&person_id).expect("person_id not in map");
        self.track_to_person.remove(&track_id);
        tracing::debug!("Active person removed: person {}", person_id);
    }

    /// Return the current active track for a person.
    #[must_use]
    pub fn track_for(&self, person_id: i64) -> Option<i64> {
        self.person_to_track.get(&person_id).copied()
    }

    /// Return the current person represented by a track.
    #[must_use]
    pub fn person_for(&self, track_id: i64) -> Option<i64> {
        self.track_to_person.get(&track_id).copied()
    }

    /// Clear all active associations.
    pub fn clear(&mut self) {
        self.person_to_track.clear();
        self.track_to_person.clear();
        tracing::debug!("Active track map cleared");
    }

    /// Return the number of active person-track associations.
    #[must_use]
    pub fn person_count(&self) -> usize {
        self.person_to_track.len()
    }
}

impl Default for PersonTrackMap {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assign_creates_bidirectional_association() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        assert_eq!(m.track_for(1), Some(10));
        assert_eq!(m.person_for(10), Some(1));
        assert_eq!(m.person_count(), 1);
    }

    #[test]
    fn test_assign_accepts_lists_for_bidirectional_associations() {
        let mut m = PersonTrackMap::new();
        m.assign_batch(&[1, 2], &[10, 20]);
        assert_eq!(m.track_for(1), Some(10));
        assert_eq!(m.track_for(2), Some(20));
        assert_eq!(m.person_for(10), Some(1));
        assert_eq!(m.person_for(20), Some(2));
        assert_eq!(m.person_count(), 2);
    }

    #[test]
    fn test_assign_replaces_previous_track_for_person() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        m.assign(1, 20);
        assert_eq!(m.track_for(1), Some(20));
        assert_eq!(m.person_for(10), None);
        assert_eq!(m.person_for(20), Some(1));
        assert_eq!(m.person_count(), 1);
    }

    #[test]
    fn test_assign_replaces_previous_person_for_track() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        m.assign(2, 10);
        assert_eq!(m.track_for(1), None);
        assert_eq!(m.track_for(2), Some(10));
        assert_eq!(m.person_for(10), Some(2));
        assert_eq!(m.person_count(), 1);
    }

    #[test]
    fn test_remove_track_removes_both_sides() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        m.remove_track(10);
        assert_eq!(m.track_for(1), None);
        assert_eq!(m.person_for(10), None);
        assert_eq!(m.person_count(), 0);
    }

    #[test]
    fn test_remove_person_removes_both_sides() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        m.remove_person(1);
        assert_eq!(m.track_for(1), None);
        assert_eq!(m.person_for(10), None);
        assert_eq!(m.person_count(), 0);
    }

    #[test]
    fn test_clear_removes_all_active_associations() {
        let mut m = PersonTrackMap::new();
        m.assign(1, 10);
        m.assign(2, 20);
        m.clear();
        assert_eq!(m.track_for(1), None);
        assert_eq!(m.track_for(2), None);
        assert_eq!(m.person_for(10), None);
        assert_eq!(m.person_for(20), None);
        assert_eq!(m.person_count(), 0);
    }
}
