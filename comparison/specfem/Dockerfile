# SPECFEM3D for the comparison, on the Mac and on Graviton alike (arm64).
#   docker build --build-arg PRECISION=double -t specfem-comparison:double comparison/specfem
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
ARG PRECISION=double
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates gfortran gcc g++ make libopenmpi-dev openmpi-bin bc gawk && rm -rf /var/lib/apt/lists/*
COPY build.sh model_external_values.F90 plane_wave.patch regular_mesh.patch /comparison/
RUN bash /comparison/build.sh $PRECISION /opt/specfem3d && rm -rf /opt/specfem3d/obj /opt/specfem3d/.git
COPY run_case.sh /comparison/
