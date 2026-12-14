# Packet table input

`FlowArchive` opens two uncompressed NumPy files in read-only memory-mapped mode.
Keep the same flow order in both files and in any saved split.

| File | Recommended dtype | Shape | Contents |
| --- | --- | --- | --- |
| `flows_X.npy` | float32 | `[N, S, 56]` | One bidirectional flow per row, packets in capture order, right-padded to S slots |
| `flows_y.npy` | int64 | `[N]` | Integer class IDs covering `0..C-1` |

The reader takes the first `T` slots, with `T=20` by default and `1 <= T <= S`.
It reads 22 feature columns and one packet marker. When building a compatible
array, unused columns can stay at `-1`. Keep positive frame numbers in column 4
for real packets and `-1` there for padding. Each prefix needs at least one real packet.

## Field order and units

Both indices below start at zero. The input file must already contain the
scaled values shown here. The only feature transformation in `read()` is
the conversion of `tcp.segment` to a presence indicator.

- `length(b) = clip(b, 0, 1500) / 1500` for lengths in bytes.
- `delta(s) = log1p(clip(s, 0, 8)) / log(9)` for intervals in seconds.
- `scale(v, m) = clip(v, 0, m) / m` for bounded numeric codes.

| Model | NPY | Field | Stored value on a real packet |
| ---: | ---: | --- | --- |
| 0 | 2 | `frame.time_delta` | `delta(s)` of the capture frame interval |
| 1 | 7 | `ip.version` | IP version number |
| 2 | 8 | `ip.hdr_len` | `length(b)` of IP header |
| 3 | 10 | `ip.dsfield.dscp` | DSCP code |
| 4 | 12 | `ip.len` | `length(b)` of IP packet |
| 5 | 17 | `ip.flags.mf` | More Fragments flag |
| 6 | 18 | `ip.frag_offset` | `scale(v, 8191)` of the extracted fragment offset |
| 7 | 20 | `ip.proto` | `scale(v, 255)` of the protocol number |
| 8 | 28 | `tcp.hdr_len` | `length(b)` of TCP header |
| 9 | 30 | `tcp.flags.res` | Reserved bits as extracted |
| 10 | 31 | `tcp.flags.cwr` | CWR flag |
| 11 | 32 | `tcp.flags.urg` | URG flag |
| 12 | 33 | `tcp.flags.ack` | ACK flag |
| 13 | 34 | `tcp.flags.push` | PSH flag |
| 14 | 35 | `tcp.flags.reset` | RST flag |
| 15 | 36 | `tcp.flags.syn` | SYN flag |
| 16 | 37 | `tcp.flags.fin` | FIN flag |
| 17 | 44 | `tcp.time_delta` | `delta(s)` of the TCP stream interval |
| 18 | 47 | `tcp.segment` | Reassembly frame reference or `-1` if absent |
| 19 | 48 | `tcp.segment.count` | Segment count |
| 20 | 55 | `direction` | 1 for the first observed direction, 0 for reverse |
| 21 | 54 | `l4_payload_len` | `length(b)` of TCP payload or UDP datagram including its header |

The reference preprocessing takes the first value of a repeated numeric field.
For `l4_payload_len` it uses `tcp.len` when present, otherwise `udp.length`,
falling back to zero. Interval fields come from the packet dissector. In a
multi-flow capture, the previous frame can belong to another flow.

## Missing fields and padding

Start missing cells at `-1` before applying the scaling rules on real packets.
Clipping maps a missing scaled value to zero. Unscaled missing fields retain
`-1`. For `tcp.segment`, the reader preserves `-1` and maps every other value
to `float(value > 0)`. Keep the source in float32 to avoid overflow before
this conversion. The reader rejects nonfinite inputs and any resulting feature
outside the finite FP16 range.

On padded rows the reference archive sets `ip.flags.mf` and `direction` to
zero and the other 20 retained fields to `-1`. Only `frame.number > 0`
determines packet validity. The returned additive attention mask contains
`0.0` for real packets and `-10000.0` for padding. There is no per-cell mask.

## Reading a batch

```python
from prototab_edge.data import FlowArchive, make_split

archive = FlowArchive("flows_X.npy", "flows_y.npy", window=20)
split = make_split(archive.y, fold=0, seed=999)
x, attn_mask, y = archive.read(split["train"][:64])
# float32 [B, 20, 22], float32 [B, 1, 1, 20], int64 [B]
valid_packets = attn_mask[:, 0, 0] == 0
```

`make_split` uses scikit-learn's shuffled stratified three-fold split.
Choose fold 0, 1 or 2 for testing. A second stratified split reserves 10%
of the remaining rows for validation, using the same seed. The split operates
on individual rows and does not enforce group separation.

To reuse exact indices, save `np.savez("fold0.npz", **split)` and call
`load_split("fold0.npz", len(archive))` from `prototab_edge.data`.
The three arrays `train`, `val` and `test` must be nonempty integer vectors
that cover each source row exactly once. Preserve the original row order
and label mapping because index validation alone cannot detect reordered data.
