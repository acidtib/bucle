use std::{env, path::PathBuf};

use super::*;
use crate::gguf_architecture;

fn metadata() -> HashMap<&'static str, Value<'static>> {
    use Value::{Bool, F32, U32};

    HashMap::from([
        ("bailingmoe2_loop.embedding_length", U32(256)),
        ("bailingmoe2_loop.context_length", U32(4096)),
        ("bailingmoe2_loop.vocab_size", U32(1024)),
        ("bailingmoe2_loop.block_count", U32(7)),
        ("bailingmoe2_loop.loop.start", U32(2)),
        ("bailingmoe2_loop.loop.end", U32(5)),
        ("bailingmoe2_loop.loop.count", U32(3)),
        ("bailingmoe2_loop.loop.gate_rank", U32(16)),
        ("bailingmoe2_loop.attention.head_count", U32(8)),
        ("bailingmoe2_loop.attention.head_count_kv", U32(2)),
        ("bailingmoe2_loop.attention.key_length", U32(32)),
        ("bailingmoe2_loop.attention.value_length", U32(32)),
        ("bailingmoe2_loop.rope.dimension_count", U32(16)),
        ("bailingmoe2_loop.rope.freq_base", F32(10_000.0)),
        (
            "bailingmoe2_loop.attention.layer_norm_rms_epsilon",
            F32(1e-6),
        ),
        ("bailingmoe2_loop.leading_dense_block_count", U32(1)),
        ("bailingmoe2_loop.feed_forward_length", U32(512)),
        ("bailingmoe2_loop.expert_count", U32(16)),
        ("bailingmoe2_loop.expert_used_count", U32(4)),
        ("bailingmoe2_loop.expert_feed_forward_length", U32(64)),
        ("bailingmoe2_loop.expert_group_count", U32(4)),
        ("bailingmoe2_loop.expert_group_used_count", U32(2)),
        ("bailingmoe2_loop.expert_shared_count", U32(2)),
        (
            "bailingmoe2_loop.expert_shared_feed_forward_length",
            U32(128),
        ),
        ("bailingmoe2_loop.expert_weights_scale", F32(2.5)),
        ("bailingmoe2_loop.expert_gating_func", U32(2)),
        ("bailingmoe2_loop.expert_weights_norm", Bool(true)),
    ])
}

fn rejects_count(key: &'static str, value: u32, error: &str) {
    let mut metadata = metadata();
    assert!(metadata.insert(key, Value::U32(value)).is_some());
    let result = RingLoopConfig::read(Metadata(&metadata)).unwrap_err();
    assert!(result.to_string().contains(error), "{key}: {result:#}");
}

#[test]
fn config_derives_visits_and_slots() {
    let metadata = metadata();
    let (config, schedule) = RingLoopConfig::read(Metadata(&metadata)).unwrap();
    assert_eq!(
        (config.loop_start, config.loop_end, config.passes),
        (2, 5, 3)
    );
    assert_eq!(schedule.visits().len(), 13);
    assert_eq!(
        schedule.physical_by_slot(),
        [0, 1, 2, 3, 4, 5, 6, 2, 3, 4, 2, 3, 4]
    );
    assert_eq!(schedule.with_passes(1).unwrap().visits().len(), 7);
}

#[test]
fn config_rejects_invalid_loop_ranges_and_zero_passes() {
    rejects_count("bailingmoe2_loop.loop.start", 5, "invalid loop schedule");
    rejects_count("bailingmoe2_loop.loop.end", 8, "invalid loop schedule");
    rejects_count("bailingmoe2_loop.loop.count", 0, "invalid loop schedule");
}

#[test]
fn config_rejects_invalid_attention_heads() {
    rejects_count("bailingmoe2_loop.attention.head_count", 6, "head counts");
    rejects_count("bailingmoe2_loop.attention.head_count_kv", 3, "head counts");
    rejects_count("bailingmoe2_loop.attention.head_count_kv", 0, "head counts");
    rejects_count("bailingmoe2_loop.attention.key_length", 31, "key_length");
    rejects_count(
        "bailingmoe2_loop.attention.value_length",
        31,
        "value_length",
    );
    rejects_count(
        "bailingmoe2_loop.rope.dimension_count",
        15,
        "dimension_count",
    );
}

#[test]
fn config_rejects_invalid_expert_counts() {
    rejects_count("bailingmoe2_loop.expert_count", 0, "expert_count");
    rejects_count(
        "bailingmoe2_loop.expert_used_count",
        17,
        "expert_used_count",
    );
    rejects_count(
        "bailingmoe2_loop.expert_group_count",
        3,
        "expert_group_count",
    );
    rejects_count(
        "bailingmoe2_loop.expert_group_used_count",
        5,
        "expert_group_used_count",
    );
    rejects_count(
        "bailingmoe2_loop.expert_group_used_count",
        0,
        "expert_group_used_count",
    );
    rejects_count(
        "bailingmoe2_loop.expert_group_count",
        16,
        "expert group sizes",
    );
    rejects_count(
        "bailingmoe2_loop.expert_used_count",
        9,
        "expert group sizes",
    );
    rejects_count(
        "bailingmoe2_loop.expert_shared_count",
        0,
        "expert_shared_count",
    );
    rejects_count(
        "bailingmoe2_loop.expert_shared_count",
        3,
        "expert_shared_count",
    );
}

#[test]
#[ignore = "requires BUCLE_RINGLOOP_MODEL"]
fn loads_published_ringloop_gguf() {
    let path = PathBuf::from(env::var_os("BUCLE_RINGLOOP_MODEL").expect("BUCLE_RINGLOOP_MODEL"));
    assert_eq!(gguf_architecture(&path).unwrap(), "bailingmoe2_loop");
    let model = RingLoopModel::load(&path).unwrap();
    assert_eq!(
        model.config(),
        &RingLoopConfig {
            width: 2048,
            context: 32_768,
            vocab: 157_184,
            layers: 20,
            loop_start: 5,
            loop_end: 15,
            passes: 2,
            gate_rank: 64,
            heads: 16,
            kv_heads: 4,
            head_width: 128,
            rope_width: 64,
            rope_base: 600_000.0,
            epsilon: 1e-6,
            dense_layers: 1,
            dense_width: 5120,
            experts: 256,
            experts_used: 8,
            expert_width: 512,
            expert_groups: 8,
            expert_groups_used: 4,
            shared_experts: 1,
            shared_width: 512,
            expert_scale: 2.5,
        }
    );
    let schedule = model.schedule();
    assert_eq!(schedule.passes(), 2);
    assert_eq!(schedule.visits().len(), 30);
    assert_eq!(
        schedule.physical_by_slot(),
        (0..20).chain(5..15).collect::<Vec<_>>()
    );
    let expected_visits = (0..15)
        .map(|layer| (layer, 0, layer))
        .chain((5..15).zip(20..30).map(|(layer, slot)| (layer, 1, slot)))
        .chain((15..20).map(|layer| (layer, 0, layer)));
    assert!(
        schedule
            .visits()
            .iter()
            .map(|visit| (visit.layer, visit.pass, visit.slot))
            .eq(expected_visits)
    );
    let mut tensors = 3;
    assert_eq!(model.weights.layers.len(), 20);
    for (layer, weights) in model.weights.layers.iter().enumerate() {
        assert_eq!(matches!(weights.ffn, Ffn::Dense(_)), layer == 0);
        assert_eq!(weights.loop_weights.is_some(), (5..15).contains(&layer));
        tensors += 6;
        tensors += match weights.ffn {
            Ffn::Dense(_) => 3,
            Ffn::Moe { .. } => 8,
        };
        if weights.loop_weights.is_some() {
            tensors += 7;
        }
    }
    assert_eq!(tensors, 348);
    println!(
        "Loaded bailingmoe2_loop: {tensors} tensor shapes validated, 30 visits, 20 + 10 slots"
    );
}
