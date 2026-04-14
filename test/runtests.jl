using BigFloatGaussQuadrature
using FastGaussQuadrature
using GaussQuadrature
using LegendrePolynomials
using Roots
using Test

@testset "BigFloatGaussQuadrature.jl" begin
    @testset "Basic rule properties" begin
        for T in (Float64, BigFloat)
            nvals = T == Float64 ? (4, 8, 16, 64) : (4, 8, 16, 32)
            for n in nvals
                x, w = BigFloatGaussQuadrature.gausslegendre(n; T = T)
                @test length(x) == n
                @test length(w) == n
                @test all(isfinite, x)
                @test all(isfinite, w)
                @test all(>(zero(T)), w)
                @test all(diff(x) .> zero(T))
                @test isapprox(sum(w), T(2); rtol = T == Float64 ? 1e-14 : 10 * sqrt(eps(T)))

                @inbounds for j in 1:fld(n, 2)
                    @test isapprox(x[j], -x[n + 1 - j]; rtol = T == Float64 ? 1e-14 : 10 * sqrt(eps(T)))
                    @test isapprox(w[j], w[n + 1 - j]; rtol = T == Float64 ? 1e-14 : 10 * sqrt(eps(T)))
                end
            end
        end
    end

    @testset "Mapped interval" begin
        setprecision(256) do
            a = BigFloat(0)
            b = BigFloat(2)
            x, w = BigFloatGaussQuadrature.gausslegendre(a, b, 32; T = BigFloat)
            @test all(xi -> a <= xi <= b, x)
            @test all(>(0), w)
            @test isapprox(sum(w), b - a; rtol = 10 * sqrt(eps(BigFloat)))
        end
    end

    @testset "LegendrePolynomials + Roots accuracy" begin
        setprecision(256) do
            for n in (8, 16, 32, 64)
                x_pkg, w_pkg = BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                x_seed, _ = FastGaussQuadrature.gausslegendre(n)

                x_root = fzero.((x -> Pl(x, n),), (x -> dnPl(x, n, 1),), BigFloat.(x_seed))
                p = dnPl.(x_root, n, 1)
                w_root = BigFloat(2) ./ ((one(BigFloat) .- x_root .* x_root) .* (p .* p))

                @test maximum(abs.(x_pkg .- x_root)) <= BigFloat(1e-55)
                @test maximum(abs.(w_pkg .- w_root)) <= BigFloat(1e-55)
            end
        end
    end

    @testset "GaussQuadrature comparison" begin
        setprecision(256) do
            for n in (16, 32, 64)
                x_pkg, w_pkg = BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                x_gq, w_gq = GaussQuadrature.legendre(BigFloat, n)

                @test maximum(abs.(x_pkg .- x_gq)) <= BigFloat(1e-55)
                @test maximum(abs.(w_pkg .- w_gq)) <= BigFloat(1e-55)
                @test isapprox(sum(w_pkg), sum(w_gq); rtol = 10 * sqrt(eps(BigFloat)))
            end
        end
    end

    @testset "Moment exactness on [-1, 1]" begin
        # Gauss-Legendre with n points should integrate monomials exactly up to degree 2n-1.
        for n in (16, 32)
            x64, w64 = BigFloatGaussQuadrature.gausslegendre(n; T = Float64)
            for k in 0:(2n - 1)
                approx = sum(w64 .* (x64 .^ k))
                exact = isodd(k) ? 0.0 : 2.0 / (k + 1)
                @test isapprox(approx, exact; rtol = 2e-13, atol = 2e-13)
            end
        end

        setprecision(256) do
            for n in (16, 32, 64)
                xbf, wbf = BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                for k in 0:(2n - 1)
                    approx = sum(wbf .* (xbf .^ k))
                    exact = isodd(k) ? zero(BigFloat) : BigFloat(2) / BigFloat(k + 1)
                    @test isapprox(approx, exact; rtol = BigFloat(1e-48), atol = BigFloat(1e-58))
                end
            end
        end
    end

    @testset "GaussQuadrature perf/alloc snapshot" begin
        setprecision(256) do
            for n in (32, 64)
                BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                GaussQuadrature.legendre(BigFloat, n)

                t_pkg = @elapsed BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                b_pkg = @allocated BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)
                a_pkg = @allocations BigFloatGaussQuadrature.gausslegendre(n; T = BigFloat)

                t_gq = @elapsed GaussQuadrature.legendre(BigFloat, n)
                b_gq = @allocated GaussQuadrature.legendre(BigFloat, n)
                a_gq = @allocations GaussQuadrature.legendre(BigFloat, n)

                @info "Performance comparison (prec=256)" n t_pkg b_pkg a_pkg t_gq b_gq a_gq

                @test t_pkg > 0
                @test t_gq > 0
                @test b_pkg >= 0
                @test b_gq >= 0
                @test a_pkg >= 0
                @test a_gq >= 0
            end
        end
    end
end
