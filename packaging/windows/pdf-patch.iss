; Build with ISCC /DAppVersion=<pyproject version> /DArtifactName=<output stem>.
[Setup]
AppId={{D64A28E8-23F9-4DBB-B356-F904305AC7B9}
AppName=pdf-patch
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\pdf-patch
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=yes
SetupIconFile=..\..\src\pdf_patch\assets\icon\pdf-patch.ico
UninstallDisplayIcon={app}\pdf-patch.exe
OutputDir=..\..\release-assets
OutputBaseFilename={#ArtifactName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\..\dist\pdf-patch\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\pdf-patch"; Filename: "{app}\pdf-patch.exe"
