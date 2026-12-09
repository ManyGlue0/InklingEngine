//! The adapter writer produces a GGUF that the reader (and so `--lora`) understands.
use inkling_train::adapter::{Meta, Tensor, write};

#[test]
fn round_trip() {
    let dir = std::env::temp_dir().join(format!("inkling-adapter-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.gguf");
    let a: Vec<f32> = (0..3 * 64).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..5 * 3).map(|i| -(i as f32)).collect();
    let tensors = [
        Tensor { name: "blk.0.attn_q.weight.lora_a".into(), dims: [64, 3], data: a.clone() },
        Tensor { name: "blk.0.attn_q.weight.lora_b".into(), dims: [3, 5], data: b.clone() },
    ];
    let meta = [
        ("general.architecture", Meta::Str("inkling2".into())),
        ("general.type", Meta::Str("adapter".into())),
        ("adapter.type", Meta::Str("lora".into())),
        ("adapter.lora.alpha", Meta::F32(6.0)),
        ("training.steps", Meta::U32(7)),
    ];
    write(&path, &meta, &tensors).unwrap();
    let g = inkling_core::Gguf::open(&path).unwrap();
    assert_eq!(g.str("general.type").unwrap(), "adapter");
    assert_eq!(g.str("adapter.type").unwrap(), "lora");
    assert_eq!(g.f64("adapter.lora.alpha").unwrap(), 6.0);
    assert_eq!(g.u64("training.steps").unwrap(), 7);
    for (t, want) in tensors.iter().zip([&a, &b]) {
        let info = g.require(&t.name).unwrap();
        assert_eq!(info.dims, t.dims.to_vec());
        let got: Vec<f32> = g.data(info).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(&got, want);
    }
    drop(g);
    std::fs::remove_dir_all(&dir).ok();
}
