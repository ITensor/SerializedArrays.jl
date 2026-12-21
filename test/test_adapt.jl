using Adapt: Adapt, adapt
using JLArrays: JLArray
using LinearAlgebra: Diagonal, Symmetric, UpperTriangular
using SerializedArrays: SerializedArray, disk, memory
using StableRNGs: StableRNG
using Test: @test, @testset
using TestExtras: @constinferred

elts = (Float32, Float64, Complex{Float32}, Complex{Float64})
arrayts = (Array, JLArray)
@testset "adapt (eltype=$elt, arraytype=$arrayt)" for elt in elts,
        arrayt in arrayts

    rng = StableRNG(123)
    x = arrayt(randn(rng, elt, 4, 4))
    y = PermutedDimsArray(x, (2, 1))
    a = adapt(SerializedArray, x)
    @test a isa SerializedArray{elt, 2, arrayt{elt, 2}}
    b = adapt(SerializedArray, y)
    @test b isa
        PermutedDimsArray{
        elt,
        2,
        (2, 1),
        (2, 1),
        <:SerializedArray{elt, 2, <:arrayt{elt, 2}},
    }
    @test parent(b) == a
end

struct Container{A, B}
    a::A
    b::B
end
Adapt.@adapt_structure Container

@testset "disk and memory (eltype=$elt, arraytype=$arrayt)" for elt in elts,
        arrayt in arrayts

    rng = StableRNG(123)
    x = arrayt(randn(rng, elt, 4, 4))
    y = arrayt(randn(rng, elt, 3))

    # Containers are recursed into.
    for c in ((x, y), (; x, y))
        d = disk(c)
        @test d[1] isa SerializedArray{elt, 2, <:arrayt{elt, 2}}
        @test d[2] isa SerializedArray{elt, 1, <:arrayt{elt, 1}}
        @test memory(d) == c
    end
    d = disk(Container(x, y))
    @test d.a isa SerializedArray{elt, 2, <:arrayt{elt, 2}}
    @test d.b isa SerializedArray{elt, 1, <:arrayt{elt, 1}}
    m = memory(d)
    @test m.a == x
    @test m.b == y
    @test m.a isa arrayt{elt, 2}

    # Arrays of arrays keep their structure, their elements move to disk.
    v = [x, 2x]
    d = disk(v)
    @test d isa Vector
    @test all(a -> a isa SerializedArray{elt, 2, <:arrayt{elt, 2}}, d)
    @test memory(d) == v
    @test all(a -> a isa arrayt{elt, 2}, memory(d))

    # Wrappers of arrays of arrays keep the wrapper, as `adapt` does by default.
    w = view([x, 2x, 3x], 2:3)
    d = disk(w)
    @test d isa SubArray
    @test all(a -> a isa SerializedArray{elt, 2, <:arrayt{elt, 2}}, d)
    @test memory(d) == w

    # Common wrappers are serialized whole, wrapper included.
    for w in (
            view(x, 1:2, :), PermutedDimsArray(x, (2, 1)), reshape(view(x, :, 1:2), 2, 4),
            transpose(x), adjoint(x),
        )
        d = disk(w)
        @test d isa SerializedArray{elt, 2, typeof(w)}
        @test copy(memory(d)) == copy(w)
    end

    # Ranges stay as they are.
    @test disk(Base.OneTo(3)) === Base.OneTo(3)
    @test disk(2:5) === 2:5
end

@testset "disk and memory of LinearAlgebra wrappers" begin
    x = randn(StableRNG(123), 3, 3)
    for w in (
            Diagonal(x), UpperTriangular(x), Symmetric(x), reinterpret(Float32, x),
            reinterpret(reshape, Float32, x),
        )
        d = disk(w)
        @test d isa SerializedArray{eltype(w), ndims(w), typeof(w)}
        @test memory(d) == w
    end
end

# An array type whose `adapt_structure` recurses into its storage, like a GPU-friendly
# structured array. Not loaded back with `memory`, since a type defined inside a
# `@safetestset` module can't be deserialized.
struct Doubled{T, A <: AbstractVector{T}} <: AbstractVector{T}
    parent::A
end
Base.size(a::Doubled) = size(a.parent)
Base.getindex(a::Doubled, i::Int) = 2 * a.parent[i]
Adapt.adapt_structure(to, a::Doubled) = Doubled(adapt(to, a.parent))

@testset "disk serializes custom array types whole" begin
    a = Doubled(randn(StableRNG(123), 3))
    d = disk(a)
    @test d isa SerializedArray{Float64, 1, typeof(a)}
    c = disk((; a))
    @test c.a isa SerializedArray{Float64, 1, typeof(a)}
end
