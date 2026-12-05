# Allow this PC's current public IP (/32) on SSH 22, app 8000 and Grafana 3000.
# Run it again whenever your ISP or VPN changes your outgoing IP (existing rules are kept).
#   powershell -File deploy/aws/allow_my_ip.ps1 -SecurityGroupId sg-... [-Profile mlops] [-Region ap-southeast-2]
param(
  [Parameter(Mandatory = $true)][string]$SecurityGroupId,
  [string]$Profile = "mlops",
  [string]$Region = "ap-southeast-2"
)
$aws = (Get-Command aws -ErrorAction SilentlyContinue).Source
if (-not $aws) { $aws = "$env:LOCALAPPDATA\Programs\Amazon\AWSCLIV2\aws.exe" }
$ip = (Invoke-RestMethod "https://checkip.amazonaws.com" -TimeoutSec 10).Trim()
foreach ($port in 22, 8000, 3000) {
  & $aws ec2 authorize-security-group-ingress --profile $Profile --region $Region --group-id $SecurityGroupId `
    --ip-permissions "IpProtocol=tcp,FromPort=$port,ToPort=$port,IpRanges=[{CidrIp=$ip/32,Description=owner-only}]" 2>$null | Out-Null
}
Write-Output "current IP allowed on 22/8000/3000 (duplicates are ignored by AWS)"
