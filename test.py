import boto3

def test_s3_read():
    s3 = boto3.client("s3")
    bucket = "aitutorfiles"
    key = "Inside-OUT_Workbook_FINAL 2025_Edit.pdf"

    obj = s3.get_object(Bucket=bucket, Key=key)
    print("S3 object content length:", obj["ContentLength"])

if __name__ == "__main__":
    test_s3_read()