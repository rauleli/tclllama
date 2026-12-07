# Strict JSON codec

`tclllama::json 0.1.0` requires Tcl 8.6. The package is loaded on demand and
works with the package index and `json_codec.tcl` alone. It has no I/O, shared
request state or other runtime dependencies.

## Decode, construct and encode

```tcl
package require tclllama::json 0.1.0
namespace import ::tclllama::json::*

set bytes [encoding convertto utf-8 {{"enabled":true,"result":null}}]
set request [decode $bytes {inputBytes 1024 depth 8}]
set present [has $request result]
set kind [type [member $request result]]
set response [make object [list enabled [make boolean true] data [make array]]]
set wire [encode $response {outputBytes 1024}]
```

`decode octets ?overrides?` accepts one document, including a scalar root.
Pass bytes from binary I/O or from an explicit encoding operation. Tcl
ByteArrays and equivalent sequences with one Tcl code unit per octet are
accepted. The grammar follows RFC 8259 with a strict profile. Only the four
JSON whitespace octets are allowed outside values. A leading BOM, comments,
trailing content, duplicate decoded member names and unpaired surrogates are
rejected. Member name uniqueness applies within each object.

Every node is a two-element Tcl list `{tag payload}`.

| Tag | Payload passed to `make tag ?payload?` |
| --- | --- |
| `object` | Ordered flat list of decoded key and typed node pairs |
| `array` | List of typed nodes |
| `string` | Tcl string of Unicode scalars |
| `number` | Exact ASCII JSON number lexeme |
| `boolean` | Literal `true` or `false` |
| `null` | Empty Tcl string |

The payload defaults to the empty string. The tag distinguishes an empty
object, array, string and null. `make` checks the immediate payload and child
shapes. Supply children returned by `make` or `decode`. Pass original object
pairs to preserve duplicate detection. A Tcl dictionary already formed from
duplicate input has lost that information.

`type node` returns its tag. `payload node expected` requires the expected
tag. Use Tcl list operations to access the elements of an array payload or
iterate over object pairs. `has node key` tests presence even for null.
`member node key` returns the typed node or raises `MISSING`. These access
operations expect successfully decoded or constructed values. No value is
evaluated as Tcl code.

`encode node ?overrides?` checks the entire supplied structure and returns a
complete UTF-8 ByteArray. It preserves member encounter order and number
lexemes, omits optional whitespace, and escapes quotes, backslashes and
U+0000 through U+001F. Invalid structures fail before bytes are returned.
This format makes no canonical JSON guarantee.

## Unicode and numbers

The decoder validates RFC 3629 octets before converting string content.
Tcl 8.6 represents supplementary characters as pairs of surrogate code
units. A valid escaped pair and the equivalent literal UTF-8 decode to the
same Tcl string. In Tcl, `string length` counts two units for such a character
and one for U+0000. Standard UTF-8 uses four octets for the supplementary
character and one for U+0000. The wire form escapes U+0000. A U+FEFF inside
a string is accepted and preserved. The codec applies no Unicode
normalization. Canonically equivalent spellings can be distinct keys.

Number syntax is checked before any numerical conversion. The stored text
retains large integers, decimal spelling, exponent spelling and negative
zero. `toNumber node int64` accepts integer lexemes in the signed 64-bit
range. Integer conversion maps `-0` to zero. `toNumber node double` requests
Tcl's rounded binary64 conversion and preserves signed zero. It rejects
overflow and nonzero values rounded to zero. Finite subnormal results are
allowed. Use the retained lexeme when exact decimal value or spelling is
required. A caller enforces the bounds of its schema separately.

## Quotas

`limits ?overrides?` returns the effective dictionary. Overrides are unique
name/value pairs of decimal integers from 0 through 2147483647, with a hard
depth cap of 128 containers. Limits are inclusive. The root container has
depth 1 and a scalar root has depth 0. Keys count against member and key
limits. Values count once each, including the root and each container.

| Limit | Default | Unit and scope |
| --- | --- | --- |
| `inputBytes` | 8388608 | Input octets before decoding |
| `depth` | 64 | Open arrays and objects |
| `values` | 250000 | Total values |
| `members` | 32768 | Members per object |
| `elements` | 200000 | Elements per array |
| `keyBytes` | 8192 | Standard UTF-8 octets per decoded key |
| `stringBytes` | 4194304 | Standard UTF-8 octets per decoded string |
| `numberBytes` | 1024 | ASCII octets per number lexeme |
| `outputBytes` | 8388608 | Serialized octets including JSON escapes |

Decode uses the input and tree quotas. Encode uses the tree and output
quotas. Constructors consume caller-supplied Tcl data. The encoder validates
that data against the selected quotas before delivering a result. An upstream
reader should bound acquisition of the input. Adapters converting JSON
strings into images or other binary payloads need separate quotas before
those conversions.

## Errors

Tcl error codes start with `TCLLLAMA JSON`, followed by a category.

| Category | Condition |
| --- | --- |
| `UTF8` | Input fails scalar UTF-8 validation |
| `SYNTAX` | Grammar or leading BOM error |
| `ESCAPE` | Invalid escape spelling |
| `SURROGATE` | Isolated surrogate escape |
| `DUPLICATE` | Repeated decoded member name in one object |
| `QUOTA name` | A named limit is exceeded |
| `TYPE` | Invalid arguments, limits or incompatible value type |
| `MISSING` | Requested member is absent |
| `RANGE` | Explicit numeric conversion fails its range contract |
| `SERIALIZATION` | Invalid representation supplied to the encoder |

Document errors append a zero-based octet offset to the error code. At
end-of-input the offset can be the input length. Invalid UTF-8 identifies
the first invalid sequence and duplicates identify the second key's
opening quote. Diagnostics use fixed text and exclude document values.
