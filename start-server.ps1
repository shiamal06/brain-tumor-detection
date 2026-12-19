param(
    [int]$Port = 5000
)

$Root = $PSScriptRoot
$Prefix = "http://localhost:$Port/"

$Listener = New-Object System.Net.HttpListener
$Listener.Prefixes.Add($Prefix)

try {
    $Listener.Start()
} catch {
    Write-Host "Failed to start server on $Prefix : $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Try another port, e.g.: powershell -ExecutionPolicy Bypass -File .\start-server.ps1 -Port 8080" -ForegroundColor Yellow
    exit 1
}

Write-Host "=====================================================" -ForegroundColor Green
Write-Host "  NeuroScan Brain Tumor Detection - Local Server" -ForegroundColor Green
Write-Host "  URL: $Prefix" -ForegroundColor Cyan
Write-Host "  Serving folder: $Root" -ForegroundColor Gray
Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor Gray
Write-Host "=====================================================" -ForegroundColor Green

$MimeTypes = @{
    ".html" = "text/html; charset=utf-8"
    ".htm"  = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".png"  = "image/png"
    ".jpg"  = "image/jpeg"
    ".jpeg" = "image/jpeg"
    ".svg"  = "image/svg+xml"
    ".ico"  = "image/x-icon"
}

try {
    while ($Listener.IsListening) {
        $Context = $Listener.GetContext()
        $Request = $Context.Request
        $Response = $Context.Response

        $RelPath = [System.Uri]::UnescapeDataString($Request.Url.AbsolutePath.TrimStart('/'))
        if ([string]::IsNullOrWhiteSpace($RelPath)) {
            $RelPath = "index.html"
        }

        $FullPath = [System.IO.Path]::GetFullPath((Join-Path $Root $RelPath))
        if (-not $FullPath.StartsWith($Root, [System.StringComparison]::OrdinalIgnoreCase)) {
            $Response.StatusCode = 403
            $Bytes = [System.Text.Encoding]::UTF8.GetBytes("Forbidden")
            $Response.OutputStream.Write($Bytes, 0, $Bytes.Length)
            $Response.Close()
            continue
        }

        if (Test-Path $FullPath -PathType Leaf) {
            $Ext = [System.IO.Path]::GetExtension($FullPath).ToLowerInvariant()
            $Response.ContentType = if ($MimeTypes.ContainsKey($Ext)) { $MimeTypes[$Ext] } else { "application/octet-stream" }
            $Bytes = [System.IO.File]::ReadAllBytes($FullPath)
            $Response.StatusCode = 200
            $Response.ContentLength64 = $Bytes.Length
            $Response.OutputStream.Write($Bytes, 0, $Bytes.Length)
        } else {
            $Response.StatusCode = 404
            $Bytes = [System.Text.Encoding]::UTF8.GetBytes("Not Found")
            $Response.OutputStream.Write($Bytes, 0, $Bytes.Length)
        }

        $Response.Close()
    }
} finally {
    $Listener.Stop()
    $Listener.Close()
}
