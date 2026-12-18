; Inno Setup script for the Windows installer.
;   iscc /DMyAppVersion=1.21 packaging\installer.iss
#ifndef MyAppVersion
  #define MyAppVersion "0.0"
#endif

[Setup]
AppId={{461469CA-48B4-41BA-9582-C83357D6C877}
AppName=Textplora
AppVersion={#MyAppVersion}
AppPublisher=M. Adib Zata Ilmam
AppPublisherURL=https://github.com/zatailm/wcloudgui
DefaultDirName={autopf}\Textplora
DefaultGroupName=Textplora
; per-user by default (no administrator needed); the user can choose "for all users" in the first dialog
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\installer
OutputBaseFilename=Textplora-{#MyAppVersion}-Setup-Windows
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\LICENSE
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\Textplora.exe
#if FileExists("..\icon.ico")
SetupIconFile=..\icon.ico
#endif

[Files]
Source: "..\dist\Textplora\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "..\PRIVASI.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LISENSI_DAN_KUTIPAN.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Textplora"; Filename: "{app}\Textplora.exe"
Name: "{autodesktop}\Textplora"; Filename: "{app}\Textplora.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Run]
Filename: "{app}\Textplora.exe"; Description: "Start Textplora"; Flags: nowait postinstall skipifsilent

; Models and lexicons downloaded by the program, settings and logs are kept in the user's folder
; (.textplora, .cache\huggingface, .flair, nltk_data) and are not removed by the uninstaller.
