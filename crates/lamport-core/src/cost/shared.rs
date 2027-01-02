//! Large values returned by placement. Copies detach on the first write.

use std::collections::{BTreeMap, btree_map};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{Fractions, StepResult};

/// An independently mutable value that retains the wire format of its contents.
#[derive(Clone, Default, PartialEq)]
pub struct Shared<T>(Arc<T>);

impl<T> From<T> for Shared<T> {
    fn from(value: T) -> Self {
        Self(Arc::new(value))
    }
}

impl<T> Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Clone> DerefMut for Shared<T> {
    fn deref_mut(&mut self) -> &mut T {
        Arc::make_mut(&mut self.0)
    }
}

impl<T: fmt::Debug> fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<T: Serialize> Serialize for Shared<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_ref().serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Shared<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        T::deserialize(deserializer).map(Self::from)
    }
}

/// A placed plan's evaluation. A copy shares its stage and layer reports until
/// changed. Use `.into()` to move between this type and a plain [`StepResult`].
pub type PlacedStep = Shared<StepResult>;

impl From<PlacedStep> for StepResult {
    fn from(value: PlacedStep) -> Self {
        Arc::unwrap_or_clone(value.0)
    }
}

type Classes = BTreeMap<String, Fractions>;
type Layers = BTreeMap<String, Classes>;

/// Per-layer overrides, indexed by the decimal layer number.
///
/// Copies share the immutable map. Mutating a copy detaches its map first.
/// A plain nested `BTreeMap` converts in either direction with `.into()`.
pub type LayerPlacement = Shared<Layers>;

impl From<LayerPlacement> for Layers {
    fn from(value: LayerPlacement) -> Self {
        Arc::unwrap_or_clone(value.0)
    }
}

impl FromIterator<(String, Classes)> for LayerPlacement {
    fn from_iter<T: IntoIterator<Item = (String, Classes)>>(iter: T) -> Self {
        Layers::from_iter(iter).into()
    }
}

impl IntoIterator for LayerPlacement {
    type Item = (String, Classes);
    type IntoIter = btree_map::IntoIter<String, Classes>;

    fn into_iter(self) -> Self::IntoIter {
        Layers::from(self).into_iter()
    }
}

impl<'a> IntoIterator for &'a LayerPlacement {
    type Item = (&'a String, &'a Classes);
    type IntoIter = btree_map::Iter<'a, String, Classes>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut LayerPlacement {
    type Item = (&'a String, &'a mut Classes);
    type IntoIter = btree_map::IterMut<'a, String, Classes>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_placement_has_independent_mutation_and_the_map_wire_format() {
        let tiers = Fractions::from([("memory".into(), -0.0)]);
        let map = Layers::from([("17".into(), Classes::from([("kv".into(), tiers)]))]);
        let original = LayerPlacement::from(map.clone());
        let encoded = serde_json::to_string(&map).unwrap();
        assert_eq!(serde_json::to_string(&original).unwrap(), encoded);
        assert_eq!(format!("{original:?}"), format!("{map:?}"));
        let read: LayerPlacement = serde_json::from_str(&encoded).unwrap();
        assert_eq!(read, original);
        let mut changed = original.clone();
        assert!(Arc::ptr_eq(&original.0, &changed.0));
        for (_, classes) in &mut changed {
            classes.clear();
        }
        assert!(!Arc::ptr_eq(&original.0, &changed.0));
        assert!(changed["17"].is_empty());
        assert_eq!(Layers::from(original.clone()), map);
        assert_eq!(original.into_iter().collect::<Layers>(), map);
        assert_eq!(read["17"]["kv"]["memory"].to_bits(), (-0.0f64).to_bits());
    }
}

#[cfg(test)]
mod report_tests {
    use super::*;
    use crate::cost::LayerCost;

    #[test]
    fn copied_step_detaches_and_keeps_the_step_wire_format() {
        let raw = StepResult {
            feasible: true,
            tokens_per_step: 1.0,
            t_cpu: -0.0,
            stage_times: vec![0.5, 2.0],
            cycle: 2.0,
            tpot: 2.0,
            throughput: 0.5,
            t_draft: 0.0,
            layers: vec![LayerCost {
                index: 17,
                t_read: 0.5,
                t_comp: 0.0,
                t_sync: 0.0,
                t_cold: 0.0,
                t_layer: 0.5,
                bottleneck: "read:α".into(),
            }],
            capacity_used: [("a".into(), 1.0)].into(),
            capacity_limit: [("b".into(), 2.0)].into(),
            realisable_engine: true,
            padding_waste: 0.0,
            t_encoder: 0.0,
        };
        let original = PlacedStep::from(raw.clone());
        let mut copy = original.clone();
        assert!(Arc::ptr_eq(&original.0, &copy.0));
        copy.layers[0].bottleneck.clear();
        copy.stage_times.reverse();
        copy.capacity_used.clear();
        copy.capacity_limit.clear();
        copy.t_cpu = 1.0;
        assert!(!Arc::ptr_eq(&original.0, &copy.0));
        assert_eq!(*original, raw);
        assert_eq!(original.t_cpu.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(format!("{original:?}"), format!("{raw:?}"));
        let wire = serde_json::to_vec(&original).unwrap();
        assert_eq!(wire, serde_json::to_vec(&raw).unwrap());
        let from_wire: PlacedStep = serde_json::from_slice(&wire).unwrap();
        assert_eq!(from_wire, original);
        assert_eq!(from_wire.t_cpu.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(StepResult::from(original.clone()), raw);
        assert_eq!(StepResult::from(original), raw);
        assert_eq!(StepResult::from(copy).layers[0].bottleneck, "");
    }
}
