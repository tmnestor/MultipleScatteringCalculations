# syntax=docker/dockerfile:1
# LaTeX for the papers (LatexPDFs/): the whole of TeX Live 2026 and the fonts of LatexPDFs/shared/fonts.tex.  Apart from
# the project's image (../../Dockerfile), so that the machines that run the code need not download it.
#
#   envs/latex-run.sh LatexPDFs/ExactCouplingIntegrals/ExactCouplingIntegrals.tex
#
# The base is fixed by digest (the multi-platform index: amd64 and arm64), texlive/texlive:latest-full as of 2026-12-22.
# To move to a newer one:  docker buildx imagetools inspect texlive/texlive:latest-full   and put its Digest here.
FROM texlive/texlive@sha256:24face11dc1c64a6e650356a90ea8624d28ebabd83c2d5d7e4f611816d204b68

# fonts.tex names the STIX Two Text of macOS, a variable font, and takes its bold from the weight axis.  These are the
# same family's variable files, from the STIX project at its release v2.13b171 (SIL Open Font License).  TeX Live's
# own STIX Two Text is static: it has no weight axis, so bold text would come out regular.  It is taken out, so that
# the name can only find the variable one; its STIX Two Math stays.
ARG STIX=https://raw.githubusercontent.com/stipub/stixfonts/744a22a4dd626cd14d75728aef34fc8ad7c85db0/fonts/variable_ttf
ADD --chmod=644 --checksum=sha256:7962b8b7811e6a896c9a91a0bccbb5241047770eb24d4997c5cb5fe21d5c0df2 \
    ${STIX}/STIXTwoText%5Bwght%5D.ttf /usr/local/share/stix/STIXTwoText.ttf
ADD --chmod=644 --checksum=sha256:88c0e2e316eaff56eddc9e51e4850317e2a1e490bbf758b2dec4793aedba9c74 \
    ${STIX}/STIXTwoText-Italic%5Bwght%5D.ttf /usr/local/share/stix/STIXTwoText-Italic.ttf

# The last step builds the font database and the caches of the papers' fonts, so that no run has to, and stops the
# build if a font is missing.
COPY warm-fonts.tex /tmp/warm/warm-fonts.tex
RUN dist=$(kpsewhich -var-value TEXMFDIST) && local=$(kpsewhich -var-value TEXMFLOCAL) \
    && rm "$dist"/fonts/opentype/public/stix2-otf/STIXTwoText-*.otf \
    && mkdir -p "$local/fonts/truetype/stix" && mv /usr/local/share/stix/*.ttf "$local/fonts/truetype/stix/" \
    && mktexlsr && luaotfload-tool --update --force \
    && cd /tmp/warm && lualatex -interaction=nonstopmode -halt-on-error warm-fonts.tex && rm -r /tmp/warm

WORKDIR /work
CMD ["bash"]
