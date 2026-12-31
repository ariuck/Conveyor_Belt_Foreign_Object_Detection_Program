#!/usr/bin/env bash
# 실제 스크립트는 deploy/ec2/service.sh 다. 이 파일은 지우지 않는다.
# 이미 설치한 EC2 의 자동 백업과, 버전을 바꾸거나 되돌릴 때가 이 주소를 부른다.
exec bash "$(dirname "$0")/ec2/service.sh" "$@"
