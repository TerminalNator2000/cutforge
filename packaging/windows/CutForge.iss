; Inno Setup 6 script for CutForge Video Studio 2.14.3 (per-user Windows appliance)

#define MyAppName "CutForge Video Studio"
#define MyAppShortName "CutForge"
#define MyAppVersion "2.14.3"
#define MyAppPublisher "DDSLV"
#define MyAppExeName "CutForge.exe"

[Setup]
AppId={{7D8E5A2B-4C93-4F11-B83D-9F6A2E14C801}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppShortName}
DefaultGroupName={#MyAppShortName}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=no
DisableReadyPage=no
DisableFinishedPage=no
OutputDir=..\..\output
OutputBaseFilename=CutForge-Setup
SetupIconFile=cutforge.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "..\..\dist\CutForge\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userdesktop}\CutForge Studio"; Filename: "{app}\{#MyAppExeName}"; Parameters: "ui"; WorkingDir: "{app}"; IconFilename: "{app}\cutforge.ico"; Comment: "Launch CutForge Capture Studio in your browser"
Name: "{group}\CutForge Studio"; Filename: "{app}\{#MyAppExeName}"; Parameters: "ui"; WorkingDir: "{app}"; IconFilename: "{app}\cutforge.ico"; Comment: "Launch CutForge Capture Studio in your browser"
Name: "{group}\CutForge Command Line"; Filename: "{cmd}"; Parameters: "/K ""set ""PATH={app};%PATH%"" && title CutForge Command Line && echo CutForge Video Studio {#MyAppVersion} && echo Type CutForge --help to get started."""; WorkingDir: "{app}"; IconFilename: "{app}\cutforge.ico"; Comment: "Open a terminal with CutForge on PATH"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\bank\bank.db*"
Type: filesandordirs; Name: "{app}\examples\*.cache"
Type: filesandordirs; Name: "{app}\examples\*.frames"
Type: files; Name: "{app}\examples\*.master.mp4"
Type: files; Name: "{app}\examples\*.web.mp4"
Type: files; Name: "{app}\examples\*.srt"
Type: files; Name: "{app}\examples\*.report.*"
Type: filesandordirs; Name: "{app}\studio_projects"

[Code]
const
  EnvKey = 'Environment';

function NormalizePathEntry(const S: string): string;
var
  T: string;
begin
  T := Trim(S);
  while (Length(T) > 1) and (T[Length(T)] = '\') do
    Delete(T, Length(T), 1);
  Result := Uppercase(T);
end;

procedure AddAppToUserPath(const DirPath: string);
var
  CurrentPath, TargetNorm, Entry, Rest: string;
  SepPos: Integer;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath) then
    CurrentPath := '';

  TargetNorm := NormalizePathEntry(DirPath);
  Rest := CurrentPath;
  while Rest <> '' do
  begin
    SepPos := Pos(';', Rest);
    if SepPos > 0 then
    begin
      Entry := Copy(Rest, 1, SepPos - 1);
      Delete(Rest, 1, SepPos);
    end
    else
    begin
      Entry := Rest;
      Rest := '';
    end;
    if NormalizePathEntry(Entry) = TargetNorm then
      Exit;
  end;

  if (CurrentPath <> '') and (CurrentPath[Length(CurrentPath)] <> ';') then
    CurrentPath := CurrentPath + ';';
  CurrentPath := CurrentPath + DirPath;
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', CurrentPath);
end;

procedure RemoveAppFromUserPath(const DirPath: string);
var
  CurrentPath, NewPath, TargetNorm, Entry, Rest: string;
  SepPos: Integer;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath) then
    Exit;

  TargetNorm := NormalizePathEntry(DirPath);
  NewPath := '';
  Rest := CurrentPath;
  while Rest <> '' do
  begin
    SepPos := Pos(';', Rest);
    if SepPos > 0 then
    begin
      Entry := Copy(Rest, 1, SepPos - 1);
      Delete(Rest, 1, SepPos);
    end
    else
    begin
      Entry := Rest;
      Rest := '';
    end;
    if (Trim(Entry) <> '') and (NormalizePathEntry(Entry) <> TargetNorm) then
    begin
      if NewPath <> '' then
        NewPath := NewPath + ';';
      NewPath := NewPath + Entry;
    end;
  end;

  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', NewPath);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    AddAppToUserPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveAppFromUserPath(ExpandConstant('{app}'));
end;
