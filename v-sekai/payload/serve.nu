# Serve Ternary Bonsai 2 27B Uncensored Heretic v2 with ninfer-all on Linux.
# Run from the install directory: nu serve.nu            (two GPUs, the default)
#   one card:            nu serve.nu --gpus 1
#   three or more cards: nu serve.nu --gpus 3
# GPUs: --gpus spans that many cards with a model-parallel pipeline, one stage per card. A single
# sm_86 build is binary-compatible across mixed Ampere/Ada cards, so a 3090 + 4090 pair runs as one.
# Context: past the 262144 native window, YaRN scales positions (factor max-context / native), so the
# default 1048576 (1M) window is real when the KV pool across the cards can hold it.
# Speculation: DFlash2 with six drafts, the fastest single-stream decode.
# Routes: the first start calibrates each GPU and saves device-profile-<device>.json beside this
# script (about a minute per card); later starts load them. Delete them after changing GPU or power.
# Durable cache: evicted continuations' KV and states persist under disk-kv/ and survive restarts.
# Vision: a single card borrows device memory per encode (overlay); a multi-card split keeps the
# tower resident, because overlay cannot combine with --devices.

def main [
    --host: string = "127.0.0.1"
    --port: int = 8080
    --gpus: int = 2
    --max-context: int = 1048576
    --kv-dtype: string = "rk4v4-e8"
    --max-concurrency: int = 3
    --disk-kv-gib: int = 64
] {
    let root = $env.FILE_PWD
    let profile = ($root | path join "device-profile-0.json")
    let routes = if ($profile | path exists) { 'auto' } else { 'calibrate' }
    let diskkv = ($root | path join disk-kv)
    mkdir $diskkv
    # One pipeline stage per GPU.
    let device_args = if $gpus <= 1 {
        ["--device" "0"]
    } else {
        ["--devices" (0..<$gpus | each {|i| $i | into string} | str join ',')]
    }
    # YaRN only past the native window.
    let rope_args = if $max_context > 262144 { ["--rope-yarn"] } else { [] }
    # overlay vision cannot combine with a multi-device split; resident works on either.
    let vision_residency = if $gpus <= 1 { 'overlay' } else { 'resident' }
    (^($root | path join bin ninfer-serve) ($root | path join models bonsai2-27b-heretic.ninfer)
        --host $host --port $port
        --model-id bonsai2-27b-heretic
        ...$device_args
        --max-context $max_context ...$rope_args --kv-capacity auto --kv-dtype $kv_dtype
        --max-concurrency $max_concurrency
        --gdn-state-fp16
        --spec dflash2 --draft-tokens 6
        --device-profile $routes --device-profile-path $profile
        --disk-kv-path $diskkv --disk-kv-gib $disk_kv_gib --disk-kv-restore
        --vision --vision-residency $vision_residency --vision-max-merged 12288)
}
