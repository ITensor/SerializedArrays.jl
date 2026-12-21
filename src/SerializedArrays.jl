module SerializedArrays

export SerializedArray, disk, memory
if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("public unsafe_free!"))
end

using Adapt: Adapt, adapt
using Base.PermutedDimsArrays: genperm
using ConstructionBase: constructorof
using DiskArrays:
    DiskArrays, AbstractDiskArray, PermutedDiskArray, Unchunked, readblock!, writeblock!
using Serialization: deserialize, serialize

"""
    disk(x)

Move the arrays in `x` to disk, as `SerializedArray`s. `x` can be an array or any object
that defines `Adapt.adapt_structure`, such as a `Tuple` or `NamedTuple` of arrays, in which
case the arrays inside it are moved to disk.

An array of numbers is serialized whole, whatever its type, including wrappers like
`SubArray` or `Transpose`. An array of other objects, like an array of arrays, keeps its
structure and has its elements moved to disk.
"""
disk(x) = adapt(DiskAdaptor(), x)

"""
    memory(x)

Load the `SerializedArray`s in `x` back into memory. The inverse of [`disk`](@ref).
"""
memory(x) = adapt(MemoryAdaptor(), x)

deepmemory(x) = adapt(DeepMemoryAdaptor(), x)

struct DiskAdaptor end

abstract type AbstractMemoryAdaptor end
struct MemoryAdaptor <: AbstractMemoryAdaptor end
# Like `MemoryAdaptor` but keeps permutations lazy.
struct DeepMemoryAdaptor <: AbstractMemoryAdaptor end

# Arrays of numbers (or other isbits values) are serialized whole, arrays of other objects
# (like arrays of arrays) have their elements adapted.
serialize_whole(a::AbstractArray) = isbitstype(eltype(a)) || eltype(a) <: Number

# `DiskAdaptor` overloads `adapt` itself, so that arrays of numbers are serialized whole
# instead of `adapt_structure` recursing into wrappers and custom array types.
function Adapt.adapt(to::DiskAdaptor, a::AbstractArray)
    return serialize_whole(a) ? SerializedArray(a) : Adapt.adapt_structure(to, a)
end
Adapt.adapt(::DiskAdaptor, r::AbstractRange) = r
# Reached for arrays that aren't serialized whole once `adapt_structure` has unwrapped
# them, and for code that calls `adapt_structure` directly, like `Adapt.@adapt_structure`.
function Adapt.adapt_storage(to::DiskAdaptor, a::AbstractArray)
    return serialize_whole(a) ? SerializedArray(a) : map(adapt(to), a)
end

function Adapt.adapt_storage(to::AbstractMemoryAdaptor, a::AbstractArray)
    return serialize_whole(a) ? a : map(adapt(to), a)
end

#
# AbstractSerializedArray
#

abstract type AbstractSerializedArray{T, N} <: AbstractDiskArray{T, N} end

"""
    unsafe_free!(a::AbstractSerializedArray)

Delete the file on disk that stores `a`. Afterwards `a` can't be read or written, and
neither can any other array that uses the same file, such as a view of `a` or the array `a`
is a view of. Load what you still need with [`memory`](@ref) first.

The file of a `SerializedArray` is otherwise only deleted when the Julia process exits.
"""
function unsafe_free!(a::AbstractSerializedArray)
    rm(file(a); force = true)
    return nothing
end

const AbstractSerializedMatrix{T} = AbstractSerializedArray{T, 2}
const AbstractSerializedVector{T} = AbstractSerializedArray{T, 1}

Adapt.adapt(::DiskAdaptor, a::AbstractSerializedArray) = a

function Base.copy(a::AbstractSerializedArray)
    return copy(memory(a))
end

function _copyto_write!(dst, src)
    writeblock!(dst, src, axes(src)...)
    return dst
end
function _copyto_read!(dst, src)
    readblock!(src, dst, axes(src)...)
    return dst
end

function Base.copyto!(dst::AbstractSerializedArray, src::AbstractArray)
    return _copyto_write!(dst, src)
end
function Base.copyto!(dst::AbstractArray, src::AbstractSerializedArray)
    return _copyto_read!(dst, src)
end
# Fix ambiguity error.
function Base.copyto!(dst::AbstractSerializedArray, src::AbstractSerializedArray)
    return copyto!(dst, memory(src))
end
# Fix ambiguity error.
function Base.copyto!(dst::AbstractDiskArray, src::AbstractSerializedArray)
    return copyto!(dst, memory(src))
end
# Fix ambiguity error.
function Base.copyto!(dst::AbstractSerializedArray, src::AbstractDiskArray)
    return _copyto_write!(dst, src)
end
# Fix ambiguity error.
function Base.copyto!(dst::PermutedDimsArray, src::AbstractSerializedArray)
    return _copyto_read!(dst, src)
end

equals_serialized(a1, a2) = memory(a1) == memory(a2)

function Base.:(==)(a1::AbstractSerializedArray, a2::AbstractSerializedArray)
    return equals_serialized(a1, a2)
end
function Base.:(==)(a1::AbstractArray, a2::AbstractSerializedArray)
    return equals_serialized(a1, a2)
end
function Base.:(==)(a1::AbstractSerializedArray, a2::AbstractArray)
    return equals_serialized(a1, a2)
end

#
# SerializedArray
#

struct SerializedArray{T, N, A <: AbstractArray{T, N}, Axes} <:
    AbstractSerializedArray{T, N}
    file::String
    axes::Axes
end
file(a::SerializedArray) = getfield(a, :file)
Base.axes(a::SerializedArray) = getfield(a, :axes)
arraytype(a::SerializedArray{<:Any, <:Any, A}) where {A} = A

function SerializedArray(file::String, a::AbstractArray)
    serialize(file, a)
    ax = axes(a)
    return SerializedArray{eltype(a), ndims(a), typeof(a), typeof(ax)}(file, ax)
end
function SerializedArray(a::AbstractArray)
    return SerializedArray(tempname(), a)
end

function Base.convert(arrayt::Type{<:SerializedArray}, a::AbstractArray)
    return arrayt(a)
end

function Adapt.adapt_storage(arrayt::Type{<:SerializedArray}, a::AbstractArray)
    return convert(arrayt, a)
end

function Base.similar(a::SerializedArray, elt::Type, dims::Tuple{Vararg{Int}})
    return constructorof(arraytype(a)){elt}(undef, dims...)
end

function _memory(a::SerializedArray)
    return deserialize(file(a))::arraytype(a)
end

Adapt.adapt_storage(::AbstractMemoryAdaptor, a::SerializedArray) = _memory(a)

function Base.copy(a::SerializedArray)
    return memory(a)
end

Base.size(a::SerializedArray) = length.(axes(a))

to_axis(r::AbstractUnitRange) = r
to_axis(d::Integer) = Base.OneTo(d)

# DiskArrays interface
DiskArrays.haschunks(::SerializedArray) = Unchunked()
function DiskArrays.readblock!(
        a::SerializedArray{<:Any, N}, aout, i::Vararg{AbstractUnitRange, N}
    ) where {N}
    if i == axes(a)
        copyto!(aout, deepmemory(a))
        return a
    end
    copyto!(aout, @view memory(a)[i...])
    return a
end
function DiskArrays.writeblock!(
        a::SerializedArray{<:Any, N}, ain, i::Vararg{AbstractUnitRange, N}
    ) where {N}
    if i == axes(a)
        serialize(file(a), ain)
        return a
    end
    a′ = memory(a)
    a′[i...] = ain
    serialize(file(a), a′)
    return a
end
function DiskArrays.create_outputarray(::Nothing, a::SerializedArray, output_size::Tuple)
    return similar(a, output_size)
end

#
# PermutedSerializedArray
#

struct PermutedSerializedArray{T, N, perm, iperm, P <: AbstractArray{T, N}} <:
    AbstractSerializedArray{T, N}
    parent::P
end
Base.parent(a::PermutedSerializedArray) = getfield(a, :parent)

file(a::PermutedSerializedArray) = file(parent(a))

perm(a::PermutedDimsArray{<:Any, <:Any, p}) where {p} = p
perm(a::PermutedDiskArray{<:Any, <:Any, p}) where {p} = p
perm(a::PermutedSerializedArray{<:Any, <:Any, p}) where {p} = p
iperm(a::PermutedDimsArray{<:Any, <:Any, <:Any, ip}) where {ip} = ip
iperm(a::PermutedDiskArray{<:Any, <:Any, ip}) where {ip} = ip
iperm(a::PermutedSerializedArray{<:Any, <:Any, <:Any, ip}) where {ip} = ip

Base.axes(a::PermutedSerializedArray) = genperm(axes(parent(a)), perm(a))
Base.size(a::PermutedSerializedArray) = map(length, axes(a))

function PermutedSerializedArray(a::AbstractArray, p)
    # This returns a `PermutedDiskArray` as of:
    # https://github.com/JuliaIO/DiskArrays.jl/pull/249
    a′ = PermutedDimsArray(a, p)
    return PermutedSerializedArray{eltype(a), ndims(a), perm(a′), iperm(a′), typeof(a)}(a)
end

function Base.permutedims(a::AbstractSerializedArray, perm)
    return PermutedSerializedArray(a, perm)
end

function Base.similar(a::PermutedSerializedArray, elt::Type, dims::Tuple{Vararg{Int}})
    return similar(parent(a), elt, dims)
end

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::PermutedSerializedArray)
    return PermutedDimsArray(adapt(to, parent(a)), perm(a))
end

# Special case to eagerly instantiate permutations.
function Adapt.adapt_structure(::MemoryAdaptor, a::PermutedSerializedArray)
    return copy(deepmemory(a))
end

haschunks(a::PermutedSerializedArray) = Unchunked()
function DiskArrays.readblock!(a::PermutedSerializedArray, aout, i::OrdinalRange...)
    ip = iperm(a)
    # Permute the indices
    inew = genperm(i, ip)
    # Permute the dest block and read from the true parent
    readblock!(parent(a), PermutedDimsArray(aout, ip), inew...)
    return nothing
end
function DiskArrays.writeblock!(a::PermutedSerializedArray, v, i::OrdinalRange...)
    ip = iperm(a)
    inew = genperm(i, ip)
    # Permute the dest block and write from the true parent
    writeblock!(parent(a), PermutedDimsArray(v, ip), inew...)
    return nothing
end

#
# ReshapedSerializedArray
#

struct ReshapedSerializedArray{T, N, P <: AbstractArray{T}, Axes} <:
    AbstractSerializedArray{T, N}
    parent::P
    axes::Axes
end
Base.parent(a::ReshapedSerializedArray) = getfield(a, :parent)
Base.axes(a::ReshapedSerializedArray) = getfield(a, :axes)

file(a::ReshapedSerializedArray) = file(parent(a))

function ReshapedSerializedArray(
        a::AbstractSerializedArray,
        ax::Tuple{AbstractUnitRange{<:Integer}, Vararg{AbstractUnitRange{<:Integer}}}
    )
    return ReshapedSerializedArray{eltype(a), length(ax), typeof(a), typeof(ax)}(a, ax)
end
function ReshapedSerializedArray(
        a::AbstractSerializedArray,
        shape::Tuple{
            Union{Integer, AbstractUnitRange{<:Integer}},
            Vararg{Union{Integer, AbstractUnitRange{<:Integer}}},
        }
    )
    return ReshapedSerializedArray(a, to_axis.(shape))
end

Base.size(a::ReshapedSerializedArray) = length.(axes(a))

function Base.similar(a::ReshapedSerializedArray, elt::Type, dims::Tuple{Vararg{Int}})
    return similar(parent(a), elt, dims)
end

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::ReshapedSerializedArray)
    return reshape(adapt(to, parent(a)), axes(a))
end
function Base.copy(a::ReshapedSerializedArray)
    # `memory` instantiates `PermutedSerializedArray`, which is
    # friendlier for GPU. Consider special cases of strded arrays
    # and handle with stride manipulations.
    a′ = memory(a)
    return a′ isa Base.ReshapedArray ? copy(a′) : a′
end

function Base.reshape(a::AbstractSerializedArray, dims::Tuple{Int, Vararg{Int}})
    return ReshapedSerializedArray(a, dims)
end

DiskArrays.haschunks(a::ReshapedSerializedArray) = Unchunked()
function DiskArrays.readblock!(
        a::ReshapedSerializedArray{<:Any, N}, aout, i::Vararg{AbstractUnitRange, N}
    ) where {N}
    if i == axes(a)
        copyto!(aout, memory(a))
        return a
    end
    copyto!(aout, @view memory(a)[i...])
    return nothing
end
function DiskArrays.writeblock!(
        a::ReshapedSerializedArray{<:Any, N}, ain, i::Vararg{AbstractUnitRange, N}
    ) where {N}
    if i == axes(a)
        serialize(file(a), ain)
        return a
    end
    a′ = memory(a)
    a′[i...] = ain
    serialize(file(a), a′)
    return nothing
end

#
# SubSerializedArray
#

struct SubSerializedArray{T, N, P, I, L} <: AbstractSerializedArray{T, N}
    sub_parent::SubArray{T, N, P, I, L}
end

file(a::SubSerializedArray) = file(parent(a))

# Base methods
function Base.view(a::SerializedArray, i...)
    return SubSerializedArray(SubArray(a, Base.to_indices(a, i)))
end
function Base.view(a::SerializedArray, i::CartesianIndices)
    return SubSerializedArray(SubArray(a, Base.to_indices(a, i)))
end
Base.view(a::SubSerializedArray, i...) = SubSerializedArray(view(a.sub_parent, i...))
Base.view(a::SubSerializedArray, i::CartesianIndices) = view(a, i.indices...)
Base.size(a::SubSerializedArray) = size(a.sub_parent)
Base.axes(a::SubSerializedArray) = axes(a.sub_parent)
Base.parent(a::SubSerializedArray) = parent(a.sub_parent)
Base.parentindices(a::SubSerializedArray) = parentindices(a.sub_parent)

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::SubSerializedArray)
    return view(adapt(to, parent(a)), parentindices(a)...)
end

DiskArrays.haschunks(a::SubSerializedArray) = Unchunked()
function DiskArrays.readblock!(a::SubSerializedArray, aout, i::OrdinalRange...)
    if i == axes(a)
        copyto!(aout, deepmemory(a))
        return nothing
    end
    copyto!(aout, @view memory(a)[i...])
    return nothing
end
function DiskArrays.writeblock!(a::SubSerializedArray, ain, i::OrdinalRange...)
    if i == axes(a)
        serialize(file(a), ain)
        return a
    end
    a_parent = deepmemory(parent(a))
    pinds = parentindices(view(a.sub_parent, i...))
    a_parent[pinds...] = ain
    serialize(file(a), a_parent)
    return nothing
end

#
# TransposeSerializedArray
#

struct TransposeSerializedArray{T, P <: AbstractSerializedArray{T}} <:
    AbstractSerializedMatrix{T}
    parent::P
end
Base.parent(a::TransposeSerializedArray) = getfield(a, :parent)

file(a::TransposeSerializedArray) = file(parent(a))

Base.axes(a::TransposeSerializedArray) = reverse(axes(parent(a)))
Base.size(a::TransposeSerializedArray) = length.(axes(a))

function Base.transpose(a::AbstractSerializedArray)
    return TransposeSerializedArray(a)
end
Base.transpose(a::TransposeSerializedArray) = parent(a)

function Base.similar(a::TransposeSerializedArray, elt::Type, dims::Tuple{Vararg{Int}})
    return similar(parent(a), elt, dims)
end

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::TransposeSerializedArray)
    return transpose(adapt(to, parent(a)))
end

haschunks(a::TransposeSerializedArray) = Unchunked()
function DiskArrays.readblock!(a::TransposeSerializedArray, aout, i::OrdinalRange...)
    readblock!(parent(a), transpose(aout), reverse(i)...)
    return nothing
end
function DiskArrays.writeblock!(a::TransposeSerializedArray, ain, i::OrdinalRange...)
    writeblock!(parent(a), transpose(ain), reverse(i)...)
    return nothing
end

#
# AdjointSerializedArray
#

struct AdjointSerializedArray{T, P <: AbstractSerializedArray{T}} <:
    AbstractSerializedMatrix{T}
    parent::P
end
Base.parent(a::AdjointSerializedArray) = getfield(a, :parent)

file(a::AdjointSerializedArray) = file(parent(a))

Base.axes(a::AdjointSerializedArray) = reverse(axes(parent(a)))
Base.size(a::AdjointSerializedArray) = length.(axes(a))

function Base.adjoint(a::AbstractSerializedArray)
    return AdjointSerializedArray(a)
end
Base.adjoint(a::AdjointSerializedArray) = parent(a)
Base.adjoint(a::TransposeSerializedArray{<:Real}) = parent(a)
Base.transpose(a::AdjointSerializedArray{<:Real}) = parent(a)

function Base.similar(a::AdjointSerializedArray, elt::Type, dims::Tuple{Vararg{Int}})
    return similar(parent(a), elt, dims)
end

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::AdjointSerializedArray)
    return adjoint(adapt(to, parent(a)))
end

haschunks(a::AdjointSerializedArray) = Unchunked()
function DiskArrays.readblock!(a::AdjointSerializedArray, aout, i::OrdinalRange...)
    readblock!(parent(a), adjoint(aout), reverse(i)...)
    return nothing
end
function DiskArrays.writeblock!(a::AdjointSerializedArray, ain, i::OrdinalRange...)
    writeblock!(parent(a), adjoint(ain), reverse(i)...)
    return nothing
end

#
# Broadcast
#

using Base.Broadcast:
    BroadcastStyle, Broadcasted, DefaultArrayStyle, combine_styles, flatten

struct SerializedArrayStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
function Base.BroadcastStyle(arrayt::Type{<:AbstractSerializedArray})
    return SerializedArrayStyle{ndims(arrayt)}()
end
function Base.BroadcastStyle(
        ::SerializedArrayStyle{N}, ::SerializedArrayStyle{M}
    ) where {N, M}
    return SerializedArrayStyle{max(N, M)}()
end
function Base.BroadcastStyle(::SerializedArrayStyle{N}, ::DefaultArrayStyle{M}) where {N, M}
    return SerializedArrayStyle{max(N, M)}()
end
function Base.BroadcastStyle(::DefaultArrayStyle{M}, ::SerializedArrayStyle{N}) where {N, M}
    return SerializedArrayStyle{max(N, M)}()
end

struct BroadcastSerializedArray{T, N, BC <: Broadcasted{<:SerializedArrayStyle{N}}} <:
    AbstractSerializedArray{T, N}
    broadcasted::BC
end
function BroadcastSerializedArray(
        broadcasted::B
    ) where {B <: Broadcasted{<:SerializedArrayStyle{N}}} where {N}
    ElType = Base.Broadcast.combine_eltypes(broadcasted.f, broadcasted.args)
    return BroadcastSerializedArray{ElType, N, B}(broadcasted)
end
Base.size(a::BroadcastSerializedArray) = size(a.broadcasted)
Base.broadcastable(a::BroadcastSerializedArray) = a.broadcasted

function Adapt.adapt_structure(to::AbstractMemoryAdaptor, a::BroadcastSerializedArray)
    return Base.Broadcast.broadcasted(
        a.broadcasted.f, map(adapt(to), a.broadcasted.args)...
    )
end

function Base.copy(broadcasted::Broadcasted{SerializedArrayStyle{N}}) where {N}
    return BroadcastSerializedArray(flatten(broadcasted))
end

end
