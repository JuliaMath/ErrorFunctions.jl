using Documenter
using ErrorFunctions

DocMeta.setdocmeta!(ErrorFunctions, :DocTestSetup, :(using ErrorFunctions); recursive=true)

makedocs(;
    modules=[ErrorFunctions],
    sitename="ErrorFunctions.jl",
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true"),
    pages=[
        "Home" => "index.md",
        "Accuracy" => "accuracy.md",
        "Reference" => "reference.md",
    ],
    checkdocs=:exports,
    # Compare floating-point output to 12 digits after the decimal point: polynomial
    # evaluation uses `muladd`, so the last digit can depend on whether the CPU fuses it.
    doctestfilters=[r"(\d\.\d{12})\d+" => s"\1"],
)

deploydocs(;
    repo="github.com/JuliaMath/ErrorFunctions.jl.git",
    devbranch="main",
)
