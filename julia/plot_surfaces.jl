module PlotSurfaces

using CairoMakie
using Comonicon
using HDF5

# 同时按坐标和节点序号抽样，兼顾全价格区间和障碍附近的加密网格。
function surface_spots(spots, indices)
    lo, hi = first(indices), last(indices)
    uniform_spots = range(spots[lo], spots[hi], length=100)
    uniform_indices = range(lo, hi, length=100)
    return sort!(unique!(vcat(searchsortedfirst.(Ref(spots), uniform_spots),
        round.(Int, uniform_indices))))
end

"""
Plot PDE price and Greeks surfaces from an HDF5 file.

# Args

- `path`: input HDF5 file path.

# Options

- `-o, --out=<dir>`: output directory (default: `julia/figures/<file stem>`).
- `-z, --zoom=<range>`: barrier region spot range, e.g. `0.75,1.15` or `0.75:1.15`.
"""
Comonicon.@main function plot_surfaces(path::String=joinpath(@__DIR__, "..", "build", "snowball.h5");
    out::String="",
    zoom::String="0.75,1.15")
    parts = split(zoom, r"[,:]")
    length(parts) == 2 || error("Invalid --zoom value '$zoom' (expected LO,HI or LO:HI)")
    zoom_lo, zoom_hi = parse(Float64, parts[1]), parse(Float64, parts[2])
    zoom_lo < zoom_hi || error("Invalid --zoom range: $zoom_lo >= $zoom_hi")

    stem = first(splitext(basename(path)))
    product = titlecase(stem)
    out_dir = mkpath(isempty(out) ? joinpath(@__DIR__, "figures", stem) : out)

    h5open(path, "r") do file
        times, spots = read(file["times"]), read(file["spots"])
        full = eachindex(spots)
        zoom_idx = searchsortedfirst(spots, zoom_lo):searchsortedlast(spots, zoom_hi)
        isempty(zoom_idx) && error("No spot grid points in zoom range [$zoom_lo, $zoom_hi]")
        windows = (("Full spot range", full), ("Barrier region", zoom_idx))
        slices = Figure(size=(1120, 1120), fontsize=17)
        Label(slices[0, 1:2], "$product Greeks at valuation  ·  t = $(first(times)) years",
            fontsize=25, font=:bold, tellwidth=false)
        for (col, (title, _)) in enumerate(windows)
            Label(slices[1, col], title, font=:bold, tellwidth=false)
        end

        for (i, name) in enumerate(("price", "delta", "gamma", "theta", "vega"))
            label = name == "theta" ? "Theta (per year)" : titlecase(name)
            # HDF5.jl 将 C 写入的 [time, spot] 读成 Julia 的 [spot, time]。
            z = read(file[name])
            size(z) == (length(spots), length(times)) || error("Invalid dimensions for $name")
            fig = Figure(size=(1160, 590), fontsize=17)
            Label(fig[0, 1:2], "$product  ·  $label", fontsize=25, font=:bold, tellwidth=false)
            for (col, (title, indices)) in enumerate(windows)
                ax = Axis3(fig[1, col], title=title, xlabel="Spot", ylabel="Time (years)",
                    zlabel=label, azimuth=-1.16, elevation=0.40,
                    protrusions=(18, 86, 45, 25), zlabeloffset=65)
                js = surface_spots(spots, indices)
                surface!(ax, spots[js], times, z[js, :], colormap=:viridis, rasterize=3)
                if name != "price"
                    slice = Axis(slices[i, col], xlabel="Spot", ylabel=label)
                    lines!(slice, spots[indices], z[indices, 1], color=:teal, linewidth=2)
                end
            end
            save(joinpath(out_dir, "$(name)_surface.svg"), fig)
        end
        save(joinpath(out_dir, "greeks_valuation.svg"), slices)
    end
    println("Figures saved to ", out_dir)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PlotSurfaces.command_main()
end
