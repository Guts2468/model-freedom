# Fedora RPM wrapper for the prebuilt PyInstaller bundle (dist/model-freedom).
# scripts/build_rpm.sh stages the bundle into SOURCES as
# model-freedom-<version>-bundle.tar.gz (top-level: app/, model-freedom.desktop,
# model-freedom.svg) and invokes rpmbuild with --define "mf_version <version>".
#
# Deliberate overrides for a self-contained, pre-bundled payload:
#   - AutoReqProv: no        -> do not scan bundled ELF/libs for Requires/Provides
#   - debug_package nil      -> no debuginfo subpackages
#   - __os_install_post nil  -> no brp-strip / brp-python-bytecompile on the bundle
#   - __strip /bin/true      -> belt-and-braces against stripping bundled libs

%global debug_package %{nil}
%global __os_install_post %{nil}
%define __strip /bin/true
AutoReqProv: no

%{!?mf_version:%global mf_version 1.0.0}

Name:           model-freedom
Version:        %{mf_version}
Release:        1%{?dist}
Summary:        Local-first desktop app for discovering, configuring, and running local LLMs

# No LICENSE file exists in the project yet; set this once one is chosen.
License:        Unspecified
URL:            https://localhost/
Source0:        %{name}-%{version}-bundle.tar.gz

ExclusiveArch:  x86_64

%description
Model Freedom is a local-first desktop application for discovering, configuring,
benchmarking and chatting with local LLMs (GGUF via llama.cpp), with
multi-adapter LoRA support, saved profiles, confined file tools and opt-in
Hugging Face Hub access. No telemetry.

This package installs a self-contained PyInstaller bundle under
%{_libdir}/%{name}. llama-server from llama.cpp must be available on PATH for
inference; the package does not bundle it.

%prep
%setup -q -c -T -n mf-bundle
tar --no-same-owner -xzf %{SOURCE0}

%install
install -d %{buildroot}%{_libdir}/%{name}
cp -a app/. %{buildroot}%{_libdir}/%{name}/
chmod 0755 %{buildroot}%{_libdir}/%{name}/model-freedom

install -d %{buildroot}%{_bindir}
ln -s ../%{_lib}/%{name}/model-freedom %{buildroot}%{_bindir}/model-freedom

install -d %{buildroot}%{_datadir}/applications
install -m 0644 model-freedom.desktop %{buildroot}%{_datadir}/applications/model-freedom.desktop

install -d %{buildroot}%{_datadir}/icons/hicolor/scalable/apps
install -m 0644 model-freedom.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/model-freedom.svg

%post
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t %{_datadir}/icons/hicolor || :
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q %{_datadir}/applications || :
fi

%postun
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t %{_datadir}/icons/hicolor || :
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q %{_datadir}/applications || :
fi

%files
%{_libdir}/%{name}/
%{_bindir}/%{name}
%{_datadir}/applications/model-freedom.desktop
%{_datadir}/icons/hicolor/scalable/apps/model-freedom.svg

%changelog
* Wed Dec 23 2026 Model Freedom <noreply@localhost> - 1.0.0-1
- Initial RPM package wrapping the PyInstaller desktop bundle.
