! A smooth body laid over the material of each mesh region, for the comparison with the volume-integral solver.
!
! It replaces the file of the same name in SPECFEM3D (GPL 3), whose interface it keeps. SPECFEM3D first sets rho, vp and vs from the
! region of the mesh (model_default); this routine adds f(x) (dlambda, dmu, drho) to them, f being 1 in the core, 0 outside the body
! and the smoothstep s^3 (10 - 15 s + 6 s^2) between. DATA/body.txt holds the centre (m), the three half-axes (m), the core as a
! share of them, dlambda and dmu (Pa) and drho (kg/m3).

  module external_model
  implicit none
  double precision :: centre(3), axes(3), core, dlambda, dmu, drho
  end module external_model

  subroutine model_external_broadcast()
  use external_model
  implicit none
  integer :: ier
  ! every process reads the few numbers itself
  open(unit=97,file="DATA/body.txt",status="old",action="read",iostat=ier)
  if (ier /= 0) stop "DATA/body.txt is missing: write the case with make_case.py"
  read(97,*,iostat=ier) centre, axes, core, dlambda, dmu, drho
  if (ier /= 0) stop "DATA/body.txt needs ten numbers: centre, half-axes, core, dlambda, dmu, drho"
  close(97)
  end subroutine model_external_broadcast

  subroutine model_external_values(xmesh,ymesh,zmesh,ispec,rho,vp,vs,qkappa_atten,qmu_atten,iflag_aniso,idomain_id)
  use external_model
  use generate_databases_par, only: CUSTOM_REAL
  implicit none
  double precision, intent(in) :: xmesh,ymesh,zmesh
  integer, intent(in) :: ispec
  real(kind=CUSTOM_REAL) :: vp,vs,rho,qkappa_atten,qmu_atten
  integer :: iflag_aniso,idomain_id
  double precision :: r,s,f,lambda,mu,density

  r = sqrt(((xmesh-centre(1))/axes(1))**2 + ((ymesh-centre(2))/axes(2))**2 + ((zmesh-centre(3))/axes(3))**2)
  if (r >= 1.d0) return
  s = min(1.d0, (1.d0 - r)/(1.d0 - core))
  f = s**3 * (10.d0 - 15.d0*s + 6.d0*s**2)
  density = dble(rho)
  mu = density * dble(vs)**2
  lambda = density * dble(vp)**2 - 2.d0*mu
  density = density + f*drho
  mu = mu + f*dmu
  lambda = lambda + f*dlambda
  rho = real(density,kind=CUSTOM_REAL)
  vp = real(sqrt((lambda + 2.d0*mu)/density),kind=CUSTOM_REAL)
  vs = real(sqrt(mu/density),kind=CUSTOM_REAL)
  end subroutine model_external_values
